from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn


class SinusoidalActionTimestepEncoding(nn.Module):

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        frequencies = torch.exp(
            -torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) *
            (math.log(10000.0) / half_dim))
        phases = timesteps.float().unsqueeze(-1) * frequencies
        return torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)


class SingleSpecificLinear(nn.Module):

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.empty(input_dim, output_dim))
        self.b = nn.Parameter(torch.empty(output_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5.0))
        fan_in = self.W.shape[0]
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.b, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(inputs, self.W) + self.b


class SingleSpecificMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer1 = SingleSpecificLinear(input_dim, hidden_dim)
        self.layer2 = SingleSpecificLinear(hidden_dim, output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(inputs)))


class SingleEmbodimentActionEncoder(nn.Module):

    def __init__(self,
                 action_dim: int,
                 hidden_size: int,
                 explicit_swish: bool = False) -> None:
        super().__init__()
        self.W1 = SingleSpecificLinear(action_dim, hidden_size)
        self.W2 = SingleSpecificLinear(2 * hidden_size, hidden_size)
        self.W3 = SingleSpecificLinear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalActionTimestepEncoding(hidden_size)
        self.explicit_swish = explicit_swish

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        batch_size, action_horizon = actions.shape[:2]
        expanded_timesteps = timesteps[:, None].expand(batch_size, action_horizon)
        action_features = self.W1(actions)
        timestep_features = self.pos_encoding(expanded_timesteps).to(action_features)
        mixed_features = torch.cat([action_features, timestep_features], dim=-1)
        mixed_features = self.W2(mixed_features)
        if self.explicit_swish:
            mixed_features = mixed_features * torch.sigmoid(mixed_features)
        else:
            mixed_features = F.silu(mixed_features)
        return self.W3(mixed_features)


class ActionTimestepEncoder(nn.Module):

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.time_projection = Timesteps(num_channels=256,
                                         flip_sin_to_cos=True,
                                         downscale_freq_shift=1)
        self.timestep_embedding = TimestepEmbedding(in_channels=256,
                                                    time_embed_dim=embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        dtype = next(self.timestep_embedding.parameters()).dtype
        projected = self.time_projection(timesteps).to(dtype=dtype)
        return self.timestep_embedding(projected)


class ActionAdaLayerNorm(nn.Module):

    def __init__(self, embedding_dim: int, eps: float = 1e-05) -> None:
        super().__init__()
        self.modulation = nn.Linear(embedding_dim, 2 * embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=False)

    def forward(self, hidden_states: torch.Tensor,
                timestep_embedding: torch.Tensor) -> torch.Tensor:
        modulation = self.modulation(F.silu(timestep_embedding))
        scale, shift = modulation.chunk(2, dim=-1)
        return self.norm(hidden_states) * (1.0 + scale[:, None]) + shift[:, None]


class ActionTransformerBlock(nn.Module):

    def __init__(self, hidden_size: int, num_attention_heads: int,
                 attention_head_dim: int, cross_attention_dim: int | None,
                 dropout: float, max_sequence_length: int) -> None:
        super().__init__()
        self.input_norm = ActionAdaLayerNorm(hidden_size)
        del max_sequence_length
        self.attention = Attention(query_dim=hidden_size,
                                   cross_attention_dim=cross_attention_dim,
                                   heads=num_attention_heads,
                                   dim_head=attention_head_dim,
                                   dropout=dropout,
                                   bias=True,
                                   out_bias=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(hidden_size,
                                        eps=1e-05,
                                        elementwise_affine=False)
        self.feed_forward = FeedForward(hidden_size,
                                        dropout=dropout,
                                        activation_fn='gelu-approximate',
                                        final_dropout=True,
                                        bias=True)

    def forward(self,
                hidden_states: torch.Tensor,
                timestep_embedding: torch.Tensor,
                encoder_hidden_states: torch.Tensor | None,
                encoder_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        normalized = self.input_norm(hidden_states, timestep_embedding)
        attention_output = self.attention(normalized,
                                          encoder_hidden_states=encoder_hidden_states,
                                          attention_mask=encoder_attention_mask)
        hidden_states = hidden_states + self.attention_dropout(attention_output)
        return hidden_states + self.feed_forward(self.output_norm(hidden_states))


class DeVAActionDiT(nn.Module):

    def __init__(self,
                 hidden_size: int = 1536,
                 output_dim: int = 1024,
                 num_layers: int = 16,
                 num_attention_heads: int = 32,
                 attention_head_dim: int = 48,
                 cross_attention_dim: int = 2048,
                 dropout: float = 0.2,
                 max_sequence_length: int = 1024) -> None:
        super().__init__()
        if hidden_size != num_attention_heads * attention_head_dim:
            raise ValueError(
                f'Action DiT hidden size must equal heads times head dim, got {hidden_size} and {num_attention_heads}x{attention_head_dim}.'
            )
        if num_layers % 2 != 0:
            raise ValueError(
                f'Action DiT requires an even layer count, got {num_layers}.')
        self.num_cross_attention_layers = num_layers // 2
        self.timestep_encoder = ActionTimestepEncoder(hidden_size)
        self.transformer_blocks = nn.ModuleList([
            ActionTransformerBlock(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                cross_attention_dim=cross_attention_dim if layer_index %
                2 == 0 else None,
                dropout=dropout,
                max_sequence_length=max_sequence_length)
            for layer_index in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden_size, eps=1e-06, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(hidden_size, 2 * hidden_size)
        self.proj_out_2 = nn.Linear(hidden_size, output_dim)

    def forward(self,
                hidden_states: torch.Tensor,
                timestep: torch.Tensor,
                text_features: torch.Tensor | None,
                video_features: list[torch.Tensor],
                context_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if len(video_features) != self.num_cross_attention_layers:
            raise ValueError(
                f'Action DiT requires one video feature per cross-attention layer, got {len(video_features)} and {self.num_cross_attention_layers}.'
            )
        timestep_embedding = self.timestep_encoder(timestep)
        cross_attention_index = 0
        for layer_index, block in enumerate(self.transformer_blocks):
            if layer_index % 2 == 0:
                context = video_features[cross_attention_index]
                if text_features is not None:
                    context = torch.cat([text_features, context], dim=1)
                cross_attention_index += 1
            else:
                context = None
            hidden_states = block(
                hidden_states, timestep_embedding, context,
                context_attention_mask if context is not None else None)
        shift, scale = self.proj_out_1(F.silu(timestep_embedding)).chunk(2, dim=-1)
        hidden_states = self.norm_out(hidden_states)
        hidden_states = hidden_states * (1.0 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(hidden_states)


class DeVAActionModel(nn.Module):
    """DeVA action branch conditioned on video and text features."""

    def __init__(self,
                 action_dim: int,
                 video_hidden_size: int | None = None,
                 action_hidden_size: int = 1536,
                 action_output_dim: int = 1024,
                 action_num_layers: int = 16,
                 action_num_attention_heads: int = 32,
                 action_attention_head_dim: int = 48,
                 action_cross_attention_dim: int = 2048,
                 action_dropout: float = 0.2,
                 num_future_tokens: int = 32,
                 max_sequence_length: int = 1024,
                 text_input_dim: int | None = None,
                 video_feature_dim: int | None = None,
                 ignore_context_attention_mask: bool = False,
                 explicit_swish: bool = False,
                 action_masks: list[str] | None = None) -> None:
        super().__init__()
        self.action_masks = tuple(action_masks or ())
        if action_masks is not None and (not action_masks or len(
                set(action_masks)) != len(action_masks) or any(
                    (not mask or len(mask) > action_dim for mask in action_masks))):
            raise ValueError(
                'Action masks must be unique, nonempty, and fit action_dim')
        if video_hidden_size is None and video_feature_dim is None:
            raise ValueError(
                'Either video_hidden_size or video_feature_dim is required.')
        if video_hidden_size is not None and video_feature_dim is not None and (
                video_hidden_size != video_feature_dim):
            raise ValueError(
                f'video_hidden_size and video_feature_dim must match when both are provided, got {video_hidden_size} and {video_feature_dim}.'
            )
        resolved_video_feature_dim = video_hidden_size if video_hidden_size is not None else video_feature_dim
        resolved_text_input_dim = text_input_dim if text_input_dim is not None else resolved_video_feature_dim
        if action_dim <= 0:
            raise ValueError(f'Action dimension must be positive, got {action_dim}.')
        if resolved_video_feature_dim != action_cross_attention_dim:
            raise ValueError(
                f'DeVA action cross-attention consumes video trunk features directly, so the video hidden size must match the action cross-attention dimension. Got {video_hidden_size} and {action_cross_attention_dim}.'
            )
        if num_future_tokens <= 0:
            raise ValueError(
                f'The action DiT requires at least one future token, got {num_future_tokens}.'
            )
        if max_sequence_length < num_future_tokens:
            raise ValueError(
                f'Action DiT max sequence length must cover future tokens, got {max_sequence_length} and {num_future_tokens}.'
            )
        if text_input_dim is not None and text_input_dim <= 0:
            raise ValueError(
                f'Text input dimension must be positive, got {text_input_dim}.')
        self.action_dim = action_dim
        self.text_input_dim = resolved_text_input_dim
        self.video_feature_dim = resolved_video_feature_dim
        self.num_future_tokens = num_future_tokens
        self.max_sequence_length = max_sequence_length
        self.action_encoder = SingleEmbodimentActionEncoder(
            action_dim=action_dim,
            hidden_size=action_hidden_size,
            explicit_swish=explicit_swish) if not self.action_masks else None
        self.action_dit = DeVAActionDiT(hidden_size=action_hidden_size,
                                        output_dim=action_output_dim,
                                        num_layers=action_num_layers,
                                        num_attention_heads=action_num_attention_heads,
                                        attention_head_dim=action_attention_head_dim,
                                        cross_attention_dim=action_cross_attention_dim,
                                        dropout=action_dropout,
                                        max_sequence_length=max_sequence_length)
        self.action_decoder = SingleSpecificMLP(
            input_dim=action_output_dim,
            hidden_dim=action_output_dim,
            output_dim=action_dim) if not self.action_masks else None
        self.action_heads = nn.ModuleDict({
            mask:
            nn.ModuleDict({
                'encoder':
                SingleEmbodimentActionEncoder(action_dim=len(mask),
                                              hidden_size=action_hidden_size,
                                              explicit_swish=explicit_swish),
                'decoder':
                SingleSpecificMLP(input_dim=action_output_dim,
                                  hidden_dim=action_output_dim,
                                  output_dim=len(mask))
            })
            for mask in self.action_masks
        })
        self.future_tokens = nn.Embedding(num_future_tokens, action_hidden_size)
        self.position_embedding = nn.Embedding(max_sequence_length, action_hidden_size)
        self.crossattn_emb_proj_for_action = nn.Sequential(
            nn.Linear(resolved_text_input_dim, action_cross_attention_dim), nn.GELU())
        self.ignore_context_attention_mask = ignore_context_attention_mask
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def initialize_deva_weights(self) -> None:
        self.to_empty(device=torch.device('cpu'))
        for linear in (self.action_dit.timestep_encoder.timestep_embedding.linear_1,
                       self.action_dit.timestep_encoder.timestep_embedding.linear_2):
            linear.reset_parameters()
        for block in self.action_dit.transformer_blocks:
            block.input_norm.modulation.reset_parameters()
            for linear in (block.attention.to_q, block.attention.to_k,
                           block.attention.to_v, block.attention.to_out[0]):
                linear.reset_parameters()
            block.feed_forward.net[0].proj.reset_parameters()
            block.feed_forward.net[2].reset_parameters()
        self.action_dit.proj_out_1.reset_parameters()
        self.action_dit.proj_out_2.reset_parameters()
        encoders = [head['encoder'] for head in self.action_heads.values()
                    ] if self.action_masks else [self.action_encoder]
        decoders = [head['decoder'] for head in self.action_heads.values()
                    ] if self.action_masks else [self.action_decoder]
        for encoder in encoders:
            for linear in (encoder.W1, encoder.W2, encoder.W3):
                linear.reset_parameters()
        for decoder in decoders:
            for linear in (decoder.layer1, decoder.layer2):
                linear.reset_parameters()
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.crossattn_emb_proj_for_action[0].reset_parameters()

    @property
    def text_projection(self) -> nn.Sequential:
        return self.crossattn_emb_proj_for_action

    @property
    def num_video_features(self) -> int:
        return self.action_dit.num_cross_attention_layers

    def forward(self,
                noisy_actions: torch.Tensor,
                timesteps: torch.Tensor,
                text_features: torch.Tensor | None,
                video_features: list[torch.Tensor],
                context_attention_mask: torch.Tensor | None = None,
                action_masks: list[str] | None = None) -> torch.Tensor:
        groups: dict[str, torch.Tensor] = {}
        if self.action_masks:
            if action_masks is None or len(action_masks) != noisy_actions.shape[0]:
                raise ValueError(
                    'Multi-head actions require one action mask per sample')
            for mask in action_masks:
                if mask not in self.action_heads:
                    raise KeyError(mask)
            timesteps = timesteps.expand(noisy_actions.shape[0])
            hidden_size = self.future_tokens.embedding_dim
            action_features = noisy_actions.new_zeros(
                (*noisy_actions.shape[:2], hidden_size))
            for mask in self.action_masks:
                indices = torch.tensor([
                    index for index, value in enumerate(action_masks) if value == mask
                ],
                                       device=noisy_actions.device,
                                       dtype=torch.long)
                groups[mask] = indices
                features = self.action_heads[mask]['encoder'](
                    noisy_actions[indices, :, :len(mask)], timesteps[indices])
                action_features = action_features.index_copy(0, indices, features)
        else:
            action_features = self.action_encoder(noisy_actions, timesteps)
        position_ids = torch.arange(action_features.shape[1],
                                    device=action_features.device)
        action_features = action_features + self.position_embedding(position_ids)[None]
        future_tokens = self.future_tokens.weight[None].expand(
            action_features.shape[0], -1, -1)
        hidden_states = torch.cat([future_tokens, action_features], dim=1)
        projected_text = self.crossattn_emb_proj_for_action(
            text_features) if text_features is not None else None
        outputs = self.action_dit(
            hidden_states=hidden_states,
            timestep=timesteps,
            text_features=projected_text,
            video_features=video_features,
            context_attention_mask=None
            if self.ignore_context_attention_mask else context_attention_mask)
        if self.action_masks:
            decoded = outputs.new_zeros(
                (outputs.shape[0], outputs.shape[1], self.action_dim))
            for mask, indices in groups.items():
                predictions = self.action_heads[mask]['decoder'](outputs[indices])
                decoded = decoded.index_copy(
                    0, indices, F.pad(predictions, (0, self.action_dim - len(mask))))
        else:
            decoded = self.action_decoder(outputs)
        return decoded[:, -noisy_actions.shape[1]:]
