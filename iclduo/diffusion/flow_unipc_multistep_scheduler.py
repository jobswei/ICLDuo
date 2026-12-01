import numpy as np
import torch


class FlowUniPCMultistepScheduler:

    @staticmethod
    def _apply_shift(sigmas, shift: float):
        return shift * sigmas / (1 + (shift - 1) * sigmas)

    def __init__(self,
                 num_train_timesteps: int = 1000,
                 solver_order: int = 2,
                 prediction_type: str = 'flow_prediction',
                 shift: float = 1.0,
                 use_dynamic_shifting: bool = False,
                 predict_x0: bool = True,
                 solver_type: str = 'bh2',
                 lower_order_final: bool = True,
                 disable_corrector: list[int] | None = None,
                 final_sigmas_type: str = 'zero'):
        if solver_type not in {'bh1', 'bh2'}:
            raise NotImplementedError(f'Unsupported UniPC solver_type: {solver_type}')
        self.num_train_timesteps = num_train_timesteps
        self.solver_order = solver_order
        self.prediction_type = prediction_type
        self.shift = shift
        self.use_dynamic_shifting = use_dynamic_shifting
        self.predict_x0 = predict_x0
        self.solver_type = solver_type
        self.lower_order_final = lower_order_final
        self.disable_corrector = disable_corrector or []
        self.final_sigmas_type = final_sigmas_type
        alphas = np.linspace(1, 1 / num_train_timesteps,
                             num_train_timesteps)[::-1].copy()
        base_sigmas = 1.0 - alphas
        base_sigmas = torch.from_numpy(base_sigmas).to(dtype=torch.float32)
        self.base_sigma_min = base_sigmas[-1].item()
        self.base_sigma_max = base_sigmas[0].item()
        if not use_dynamic_shifting:
            base_sigmas = self._apply_shift(base_sigmas, shift)
        self.sigma_min = base_sigmas[-1].item()
        self.sigma_max = base_sigmas[0].item()
        self.sigmas = base_sigmas
        self.timesteps = (base_sigmas * num_train_timesteps).to(dtype=torch.int64)
        self.num_inference_steps: int | None = None
        self.model_outputs = [None] * solver_order
        self.timestep_list = [None] * solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        self.this_order = 1

    @staticmethod
    def _to_float32_scalar(value: torch.Tensor) -> torch.Tensor:
        return value.to(dtype=torch.float32)

    @classmethod
    def _compute_lambda(
            cls,
            sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha, sigma = cls._sigma_to_alpha_sigma_t(sigma)
        alpha_f = cls._to_float32_scalar(alpha)
        sigma_f = cls._to_float32_scalar(sigma)
        lambda_f = torch.log(alpha_f) - torch.log(sigma_f)
        return (alpha, sigma, lambda_f)

    @staticmethod
    def _ones_scalar(device: torch.device) -> torch.Tensor:
        return torch.ones((), dtype=torch.float32, device=device)

    def set_timesteps(self,
                      num_inference_steps: int,
                      device: str | torch.device | None = None,
                      sigmas: np.ndarray | None = None,
                      mu: float | None = None,
                      shift: float | None = None) -> None:
        del mu
        self.num_inference_steps = num_inference_steps
        if sigmas is None:
            sigmas = np.linspace(self.base_sigma_max, self.base_sigma_min,
                                 num_inference_steps + 1).copy()[:-1]
        if self.use_dynamic_shifting:
            raise NotImplementedError(
                'Dynamic shifting is not implemented for this scheduler.')
        shift = self.shift if shift is None else shift
        sigmas = self._apply_shift(sigmas, shift)
        self.sigma_max = float(sigmas[0])
        self.sigma_min = float(sigmas[-1])
        if self.final_sigmas_type == 'zero':
            sigma_last = 0.0
        elif self.final_sigmas_type == 'sigma_min':
            sigma_last = self.sigma_min
        else:
            raise ValueError(f'Unsupported final_sigmas_type: {self.final_sigmas_type}')
        timesteps = sigmas * self.num_train_timesteps
        sigmas = np.concatenate([sigmas, [sigma_last]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas).to(device=device)
        self.timesteps = torch.from_numpy(timesteps).to(device=device,
                                                        dtype=torch.int64)
        self.model_outputs = [None] * self.solver_order
        self.timestep_list = [None] * self.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        self.this_order = 1

    @staticmethod
    def _sigma_to_alpha_sigma_t(
            sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (1 - sigma, sigma)

    def convert_model_output(self, model_output: torch.Tensor, sample: torch.Tensor,
                             step_index: int) -> torch.Tensor:
        if self.prediction_type != 'flow_prediction':
            raise ValueError(f'Unsupported prediction_type: {self.prediction_type}')
        sigma_t = self.sigmas[step_index].to(device=sample.device, dtype=torch.float32)
        sample = sample.float()
        model_output = model_output.float()
        if self.predict_x0:
            return sample - sigma_t * model_output
        return sample - (1 - sigma_t) * model_output

    def multistep_uni_p_bh_update(self, model_output: torch.Tensor,
                                  sample: torch.Tensor, order: int,
                                  step_index: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        x = sample
        sample_dtype = x.dtype
        sigma_t = self.sigmas[step_index + 1].to(device=x.device, dtype=torch.float32)
        sigma_s0 = self.sigmas[step_index].to(device=x.device, dtype=torch.float32)
        alpha_t, sigma_t, lambda_t = self._compute_lambda(sigma_t)
        alpha_s0, sigma_s0, lambda_s0 = self._compute_lambda(sigma_s0)
        h = lambda_t - lambda_s0
        rks = []
        d1s = []
        for i in range(1, order):
            si = step_index - i
            mi = self.model_outputs[-(i + 1)]
            sigma_si = self.sigmas[si].to(device=x.device, dtype=torch.float32)
            _, _, lambda_si = self._compute_lambda(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi.float() - m0.float()) / rk)
        has_history = len(rks) > 0
        if has_history:
            rks.append(self._ones_scalar(x.device))
            rks = torch.stack(rks, dim=0)
        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        b = []
        r = []
        b_h = hh if self.solver_type == 'bh1' else torch.expm1(hh)
        for i in range(1, order + 1):
            if has_history:
                r.append(torch.pow(rks, i - 1))
            b.append(h_phi_k * factorial_i / b_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        if len(d1s) > 0:
            d1s = torch.stack(d1s, dim=1)
            r = torch.stack(r, dim=0)
            b = torch.stack(b, dim=0)
            if order == 2:
                rhos_p = torch.full((1, ), 0.5, dtype=torch.float32, device=x.device)
            else:
                solve_r = r[:-1, :-1]
                solve_b = b[:-1]
                rhos_p = torch.linalg.solve_ex(solve_r, solve_b)[0]
            pred_res = torch.einsum('k,bkc...->bc...', rhos_p, d1s)
        else:
            pred_res = 0.0
        x_f = x.float()
        m0_f = m0.float()
        alpha_t_f = alpha_t.float()
        sigma_t_f = sigma_t.float()
        sigma_s0_f = sigma_s0.float()
        b_h_f = b_h.float()
        if self.predict_x0:
            x_t = sigma_t_f / sigma_s0_f * x_f - alpha_t_f * h_phi_1 * m0_f
            x_t = x_t - alpha_t_f * b_h_f * pred_res
        else:
            alpha_s0_f = alpha_s0.float()
            x_t = alpha_t_f / alpha_s0_f * x_f - sigma_t_f * h_phi_1 * m0_f
            x_t = x_t - sigma_t_f * b_h_f * pred_res
        return x_t.to(sample_dtype)

    def multistep_uni_c_bh_update(self, this_model_output: torch.Tensor,
                                  last_sample: torch.Tensor, this_sample: torch.Tensor,
                                  order: int, step_index: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        x = last_sample
        model_t = this_model_output
        sample_dtype = x.dtype
        sigma_t = self.sigmas[step_index].to(device=x.device, dtype=torch.float32)
        sigma_s0 = self.sigmas[step_index - 1].to(device=x.device, dtype=torch.float32)
        alpha_t, sigma_t, lambda_t = self._compute_lambda(sigma_t)
        alpha_s0, sigma_s0, lambda_s0 = self._compute_lambda(sigma_s0)
        h = lambda_t - lambda_s0
        rks = []
        d1s = []
        for i in range(1, order):
            si = step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            sigma_si = self.sigmas[si].to(device=x.device, dtype=torch.float32)
            _, _, lambda_si = self._compute_lambda(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi.float() - m0.float()) / rk)
        has_history = len(rks) > 0
        if has_history:
            rks.append(self._ones_scalar(x.device))
            rks = torch.stack(rks, dim=0)
        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        b = []
        r = []
        b_h = hh if self.solver_type == 'bh1' else torch.expm1(hh)
        for i in range(1, order + 1):
            if has_history:
                r.append(torch.pow(rks, i - 1))
            b.append(h_phi_k * factorial_i / b_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        if len(d1s) > 0:
            d1s = torch.stack(d1s, dim=1)
            r = torch.stack(r, dim=0)
            b = torch.stack(b, dim=0)
        else:
            d1s = None
            b = torch.stack(b, dim=0)
            r = torch.stack(r, dim=0) if len(r) > 0 else None
        if order == 1:
            rhos_c = torch.full((1, ), 0.5, dtype=torch.float32, device=x.device)
        else:
            assert r is not None
            rhos_c = torch.linalg.solve_ex(r, b)[0]
        if d1s is not None:
            corr_res = torch.einsum('k,bkc...->bc...', rhos_c[:-1], d1s)
        else:
            corr_res = 0.0
        d1_t = model_t.float() - m0.float()
        x_f = x.float()
        m0_f = m0.float()
        alpha_t_f = alpha_t.float()
        sigma_t_f = sigma_t.float()
        sigma_s0_f = sigma_s0.float()
        b_h_f = b_h.float()
        if self.predict_x0:
            x_t = sigma_t_f / sigma_s0_f * x_f - alpha_t_f * h_phi_1 * m0_f
            x_t = x_t - alpha_t_f * b_h_f * (corr_res + rhos_c[-1] * d1_t)
        else:
            alpha_s0_f = alpha_s0.float()
            x_t = alpha_t_f / alpha_s0_f * x_f - sigma_t_f * h_phi_1 * m0_f
            x_t = x_t - sigma_t_f * b_h_f * (corr_res + rhos_c[-1] * d1_t)
        return x_t.to(sample_dtype)

    def step(self,
             model_output: torch.Tensor,
             timestep: torch.Tensor,
             sample: torch.Tensor,
             step_index: int,
             return_dict: bool = True):
        del timestep
        if self.num_inference_steps is None:
            raise ValueError('Call set_timesteps before step().')
        use_corrector = step_index > 0 and step_index - 1 not in self.disable_corrector and (
            self.last_sample is not None)
        model_output_convert = self.convert_model_output(model_output=model_output,
                                                         sample=sample,
                                                         step_index=step_index)
        if use_corrector:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
                step_index=step_index).clone()
        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = step_index
        if self.lower_order_final:
            this_order = min(self.solver_order, len(self.timesteps) - step_index)
        else:
            this_order = self.solver_order
        self.this_order = min(this_order, self.lower_order_nums + 1)
        self.last_sample = sample
        prev_sample = self.multistep_uni_p_bh_update(model_output=model_output,
                                                     sample=sample,
                                                     order=self.this_order,
                                                     step_index=step_index).clone()
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        if not return_dict:
            return (prev_sample, )
        return {'prev_sample': prev_sample}
