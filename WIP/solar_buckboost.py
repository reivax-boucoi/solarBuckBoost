import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter

# ============================================================
# PARAMETERS
# ============================================================

# PV panel
PV_VOC = 37.3
PV_VMP = 31.1
PV_IMP = 13.2
PV_ISC = 14.06
PV_PMAX = 410.0
STC_IRRADIANCE = 1000.0

# Heater
R_HEATER = 27.3

# Converter
L = 5.3e-6
F_PWM = 150e3

# Duty cycle sweep
DUTY_MIN = 0.01
DUTY_MAX = 0.99
DUTY_STEP = 0.005

# Numerical model
PV_POINTS = 2000
SOLVER_ITERATIONS = 100

# ============================================================
# PV MODEL
# ============================================================

A_PV = np.log(1 - PV_IMP / PV_ISC) / np.log(PV_VMP / PV_VOC)


def pv_current(voltage, irradiance):
    isc = PV_ISC * irradiance / STC_IRRADIANCE
    voltage = np.asarray(voltage)

    return np.maximum(
        isc * (1 - np.clip(voltage / PV_VOC, 0, 1)**A_PV),
        0
    )


def pv_power(voltage, irradiance):
    return voltage * pv_current(voltage, irradiance)


# ============================================================
# PV CHARACTERISTICS AND MPPT
# ============================================================

pv_voltage = np.linspace(0, PV_VOC, PV_POINTS)

irr1 = 1000
irr5 = 250

pv1_current = pv_current(pv_voltage, irr1)
pv5_current = pv_current(pv_voltage, irr5)

pv1_power = pv_power(pv_voltage, irr1)
pv5_power = pv_power(pv_voltage, irr5)

i1 = np.argmax(pv1_power)
i5 = np.argmax(pv5_power)

MPP1_V, MPP1_I, MPP1_P = (
    pv_voltage[i1], pv1_current[i1], pv1_power[i1]
)

MPP5_V, MPP5_I, MPP5_P = (
    pv_voltage[i5], pv5_current[i5], pv5_power[i5]
)

print("\n========== PV MODEL ==========")
print(f"1000 W/m²: VMPP={MPP1_V:.2f} V, "
      f"IMPP={MPP1_I:.2f} A, PMPP={MPP1_P:.2f} W")

print(f"250 W/m² : VMPP={MPP5_V:.2f} V, "
      f"IMPP={MPP5_I:.2f} A, PMPP={MPP5_P:.2f} W")

# ============================================================
# BUCK-BOOST CONVERTER MODEL
# ============================================================

def solve_pv_operating_point(duty, irradiance):

    D = duty
    D2 = np.sqrt(2 * L * F_PWM / R_HEATER)

    if D + D2 < 1:
        mode = "DCM"

        def converter_current(vin):
            return vin * D**2 / (2 * L * F_PWM)

    else:
        mode = "CCM"

        def converter_current(vin):
            return vin * D**2 / (R_HEATER * (1-D)**2)

    # Bisection: Ipv = Iconverter
    vlo, vhi = 0.0, PV_VOC

    for _ in range(SOLVER_ITERATIONS):
        vmid = (vlo + vhi) / 2

        error = (
            pv_current(vmid, irradiance)
            - converter_current(vmid)
        )

        if error > 0:
            vlo = vmid
        else:
            vhi = vmid

    vin = (vlo + vhi) / 2
    iin = pv_current(vin, irradiance)
    pin = vin * iin

    if mode == "CCM":

        il_avg = iin / D
        delta_il = vin * D / (L * F_PWM)

        il_peak = il_avg + delta_il / 2
        il_min = il_avg - delta_il / 2

        il_rms = np.sqrt(il_avg**2 + delta_il**2 / 12)

        vout = vin * D / (1-D)

    else:

        il_peak = vin * D / (L * F_PWM)

        il_avg = 0.5 * il_peak * (D + D2)
        il_rms = il_peak * np.sqrt((D + D2) / 3)

        il_min = 0
        vout = vin * D / D2

    iout = vout / R_HEATER
    pout = vout * iout

    efficiency = 100 * pout / pin if pin > 0 else 0

    return {
        "mode": mode,
        "Vin": vin,
        "Iin": iin,
        "Pin": pin,
        "ILavg": il_avg,
        "ILrms": il_rms,
        "ILpeak": il_peak,
        "ILmin": il_min,
        "Vout": vout,
        "Iout": iout,
        "Pout": pout,
        "Efficiency": efficiency
    }


# ============================================================
# DUTY CYCLE SWEEP
# ============================================================

duties = np.arange(
    DUTY_MIN,
    DUTY_MAX + DUTY_STEP/2,
    DUTY_STEP
)

irradiance = 1000

results = [
    solve_pv_operating_point(d, irradiance)
    for d in duties
]


def get_array(name):
    return np.array([r[name] for r in results])


Vin = get_array("Vin")
Iin = get_array("Iin")
Pin = get_array("Pin")

ILavg = get_array("ILavg")
ILrms = get_array("ILrms")
ILpeak = get_array("ILpeak")

Vout = get_array("Vout")
Iout = get_array("Iout")
Pout = get_array("Pout")

Efficiency = get_array("Efficiency")

# Maximum output power
best_index = np.argmax(Pout)

Pmax = Pout[best_index]
Dmax = duties[best_index] * 100
Eta_max = Efficiency[best_index]

print("\n========== OPTIMAL DUTY POINT ==========")
print(f"Mode       : {results[best_index]['mode']}")
print(f"Duty cycle : {Dmax:.2f} %")
print(f"Input power: {Pin[best_index]:.2f} W")
print(f"Output power: {Pmax:.2f} W")
print(f"Efficiency : {Eta_max:.2f} %")

# ============================================================
# ENGINEERING FORMATTER
# ============================================================

def eng_axis(ax, xunit=None, yunit=None):
    if xunit:
        ax.xaxis.set_major_formatter(
            EngFormatter(unit=xunit)
        )
    if yunit:
        ax.yaxis.set_major_formatter(
            EngFormatter(unit=yunit)
        )


# ============================================================
# PLOTS: 2 x 2
# ============================================================

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

fig.subplots_adjust(
    hspace=0.4,
    wspace=0.3,
    top=0.90
)

# ============================================================
# 1. PV CHARACTERISTICS
# ============================================================

ax1 = axs[0, 0]

ax1.plot(pv_voltage, pv1_current, 'b',
         label=f"Current, {irr1} W/m²")

ax1.plot(pv_voltage, pv5_current, 'b--',
         label=f"Current, {irr5} W/m²")

ax1.set_xlabel("PV voltage")
ax1.set_ylabel("PV current", color="blue")
ax1.tick_params(axis="y", labelcolor="blue")
ax1.grid(True, alpha=0.3)

# MPPT markers
ax1.scatter(
    [MPP1_V, MPP5_V],
    [MPP1_I, MPP5_I],
    color="blue", marker="x", s=60
)

ax1.axvline(MPP1_V, color="black", ls="--", alpha=0.4)
ax1.axvline(MPP5_V, color="black", ls="--", alpha=0.4)

ax1.annotate(
    f"MPP 1000 W/m²\n{MPP1_V:.1f} V, {MPP1_I:.1f} A",
    (MPP1_V, MPP1_I),
    xytext=(-75, -25),
    textcoords="offset points",
    fontsize=8
)

ax1.annotate(
    f"MPP 250 W/m²\n{MPP5_V:.1f} V, {MPP5_I:.1f} A",
    (MPP5_V, MPP5_I),
    xytext=(-75, -25),
    textcoords="offset points",
    fontsize=8
)

# Power on secondary axis
ax2 = ax1.twinx()

ax2.plot(pv_voltage, pv1_power, 'r',
         label=f"Power, {irr1} W/m²")

ax2.plot(pv_voltage, pv5_power, 'r--',
         label=f"Power, {irr5} W/m²")

ax2.scatter(
    [MPP1_V, MPP5_V],
    [MPP1_P, MPP5_P],
    color="red", marker="x", s=60
)

ax2.set_ylabel("PV power", color="red")
ax2.tick_params(axis="y", labelcolor="red")

eng_axis(ax1, "V", "A")
eng_axis(ax2, yunit="W")

# Combined legend
handles, labels = [], []

for a in [ax1, ax2]:
    h, l = a.get_legend_handles_labels()
    handles += h
    labels += l

ax1.legend(handles, labels, fontsize=8, loc="best")
ax1.set_title("PV characteristics", pad=10)


# ============================================================
# 2. CONVERTER VOLTAGES
# ============================================================

ax = axs[0, 1]

ax.plot(duties*100, Vin, label="Vin")
ax.plot(duties*100, Vout, label="|Vout|")
ax.plot(duties*100, Vin+Vout, label="Vsw")

ax.set_xlabel("Duty cycle")
ax.set_ylabel("Voltage")
ax.set_title("Converter voltages", pad=10)

eng_axis(ax, "%", "V")

ax.grid(True, alpha=0.3)
ax.legend()


# ============================================================
# 3. CONVERTER CURRENTS
# ============================================================

ax = axs[1, 0]

ax.plot(duties*100, Iin, label="Iin")
ax.plot(duties*100, ILavg, label="IL average")
ax.plot(duties*100, ILrms, label="IL RMS")
ax.plot(duties*100, ILpeak, label="IL peak")
ax.plot(duties*100, Iout, label="Iout")

ax.set_xlabel("Duty cycle")
ax.set_ylabel("Current")
ax.set_title("Converter currents", pad=10)

eng_axis(ax, "%", "A")

ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)


# ============================================================
# 4. CONVERTER POWER
# ============================================================

ax = axs[1, 1]

ax.plot(duties*100, Pin, label="PV input power")
ax.plot(duties*100, Pout, label="Heater output power")

# Maximum output power point
ax.scatter(
    Dmax, Pmax,
    color="red", s=70, marker="x", zorder=5
)

ax.annotate(
    f"Pmax = {Pmax:.0f} W\n"
    f"D = {Dmax:.0f} %\n",
    xy=(Dmax, Pmax),
    xytext=(-75, -25),
    textcoords="offset points",
    fontsize=9,
)

ax.set_xlabel("Duty cycle")
ax.set_ylabel("Power")
ax.set_title("Converter power", pad=10)

eng_axis(ax, "%", "W")

ax.grid(True, alpha=0.3)
ax.legend()


fig.suptitle(f"Solar input buck-boost ideal solver, Irr={irradiance:.0f}W/m²",fontsize=14)

plt.show()
