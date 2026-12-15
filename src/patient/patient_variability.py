"""اختلاف المرضى: كل مريض ليه بارامترات مختلفة شوية عن المريض الاسمي."""
from dataclasses import replace

import numpy as np

from src.utils.config import PKParams, VariabilityConfig


def scaled_params(base: PKParams = PKParams(), *, V1=1.0, k10=1.0, k12=1.0, k21=1.0) -> PKParams:
    """مريض معمول بضرب كل بارامتر في معامل محدد (للسيناريوهات الثابتة).

    مثال: مريض بإخراج بطيء -> scaled_params(k10=0.6)
    """
    return replace(base,
                   V1=base.V1 * V1,
                   k10=base.k10 * k10,
                   k12=base.k12 * k12,
                   k21=base.k21 * k21)


def sample_params(rng: np.random.Generator,
                  base: PKParams = PKParams(),
                  cfg: VariabilityConfig = VariabilityConfig()) -> PKParams:
    """مريض عشوائي: كل بارامتر بيتضرب في رقم عشوائي بين (1-spread) و (1+spread)."""
    lo, hi = 1.0 - cfg.spread, 1.0 + cfg.spread
    f = rng.uniform(lo, hi, size=4)
    return scaled_params(base, V1=f[0], k10=f[1], k12=f[2], k21=f[3])


def sample_cohort(n: int, seed: int,
                  base: PKParams = PKParams(),
                  cfg: VariabilityConfig = VariabilityConfig()) -> list[PKParams]:
    """n مريض عشوائي بـ seed ثابت (لـ Monte Carlo، ونفس المرضى بيتجربوا على كل الكنترولرز)."""
    rng = np.random.default_rng(seed)
    return [sample_params(rng, base, cfg) for _ in range(n)]