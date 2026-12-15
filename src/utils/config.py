"""كل البارامترات والحدود في مكان واحد. أي رقم بتغيريه هنا بيتغير في المشروع كله."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PKParams:
    """بارامترات المريض الاسمي (Propofol، نموذج غرفتين مبسّط).

    الوحدات: الزمن بالدقيقة، الكمية mg، الحجم L، التركيز µg/mL (= mg/L).
    الأرقام مبنية على قيم Marsh المنشورة، لكن لازم تراجعيها وتكتبي مصدرها من الأبحاث اللي هتقريها.
    """
    V1: float = 4.27     # حجم غرفة الدم (L)
    k10: float = 0.119   # معدل التخلص من الجسم (1/min)
    k12: float = 0.114   # دم -> أنسجة (1/min)
    k21: float = 0.055   # أنسجة -> دم (1/min)


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.1            # خطوة المحاكاة (min) = 6 ثواني
    t_end: float = 60.0        # مدة المحاكاة (min)
    setpoint: float = 3.0      # التركيز المطلوب (µg/mL)
    c_toxic: float = 6.0       # الحد السام
    c_min_eff: float = 1.5     # الحد الأدنى الفعال
    c_warn: float = 4.5        # منطقة التحذير (75% من الحد السام)
    u_min: float = 0.0         # الجرعة مينفعش تبقى سالبة (mg/min)
    u_max: float = 10.0        # أقصى معدل ضخ (mg/min) - saturation للمضخة


@dataclass(frozen=True)
class SensorConfig:
    noise_std: float = 0.1     # انحراف معياري للـ noise (µg/mL)
    delay: float = 0.5         # تأخير القياس (min)
    dropout_start: float = -1.0  # بداية تعطّل السنسور (min)، -1 = مفيش تعطّل
    dropout_end: float = -1.0    # نهاية التعطّل (السنسور بيتجمّد على آخر قراءة)


@dataclass(frozen=True)
class VariabilityConfig:
    spread: float = 0.30       # اختلاف المرضى ±30%

@dataclass(frozen=True)
class PIDGains:
    Kp: float = 3.0
    Ki: float = 0.2
    Kd: float = 0.0
SEED = 42

@dataclass(frozen=True)
class FuzzyParams:
    e_max: float = 3.0       # تطبيع الخطأ (µg/mL)
    de_max: float = 1.0      # تطبيع معدل تغيّر الخطأ (µg/mL/min)
    u_step: float = 0.3      # أقصى تغيير في الجرعة في الخطوة الواحدة (mg/min)
    y_filter: float = 0.8    # فلتر القياس (0 = من غير فلتر)


# القيم بعد الـ tuning العادل (نتيجة tune_controllers.py)
PID_TUNED = PIDGains(Kp=2.855, Ki=0.582, Kd=0.0)
FUZZY_TUNED = FuzzyParams(e_max=3.0, de_max=1.282, u_step=0.529, y_filter=0.772)

@dataclass(frozen=True)
class SafetyConfig:
    c_cap: float = 5.0           # أقصى تركيز مسموح بيه (µg/mL)، تحت الحد السام (6) بهامش 1
    horizon_steps: int = 20      # بنتوقع التركيز بعد كام خطوة (20 = دقيقتين)
    y_filter: float = 0.8        # فلتر على قياس السنسور
    stuck_window: int = 10       # لو القياس ثابت تماماً الفترة دي (دقيقة) -> السنسور متجمّد
    fault_margin: float = 1.25   # هامش أمان إضافي لما السنسور يتعطّل
    fault_s_min: float = 2.0     # وقت العطل: نفترض إن المريض ممكن يكون حساس لحد 2x (أسوأ مريض معقول)
    scale_alpha: float = 0.02    # سرعة تعلّم "حساسية" المريض مقارنة بالمريض الاسمي