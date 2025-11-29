# 24-Fault Taxonomy for CNC Predictive Maintenance

**Version:** 2.2  
**Date:** 2025-11-29  
**Status:** Active  

---

## 📋 Executive Summary

This document defines a comprehensive **24-fault taxonomy** for CNC machine predictive maintenance, organized hierarchically across **6 major subsystems**:

- **SPINDLE** (F1-F6): 6 faults
- **TOOL** (F7-F10): 4 faults  
- **AXIS** (F11-F16): 6 faults
- **COOLANT** (F17-F19): 3 faults
- **HYDRAULIC** (F20-F22): 3 faults
- **POWER** (F23-F24): 2 faults

Total: **24 distinct failure modes** + 1 HEALTHY class

---

## 🎯 Hierarchical Classification Strategy

The model employs a **3-head architecture**:

1. **Subsystem Head** (6-class softmax): SPINDLE | TOOL | AXIS | COOLANT | HYDRAULIC | POWER
2. **Fault Head** (24-class softmax): F1-F24 classification
3. **RUL Head** (1 regression): Remaining Useful Life (hours)

**Training Loss:**

```
L_total = 0.3 * L_subsystem + 0.5 * L_fault + 0.2 * L_RUL
```

---

## 🔧 Detailed Fault Descriptions

### **SUBSYSTEM: SPINDLE** (F1-F6)

#### **F1: Bearing Outer Race Fault**

- **Component:** Spindle bearing (SKF 6206 or equivalent)
- **Criticality:** HIGH
- **Lead Time:** 2-4 weeks
- **Signature:** BPFO harmonics @ vibration (accel_x/y/z)
- **Key Features:**
  - `BPFO_band_power` (calculated @ N_balls × RPM × (1 - d/D))
  - `envelope_spectrum_peaks`
  - `accel_rms` (RMS trend over time)
- **Typical Progression:**
  - **Early** (HI=0.75): Subtle BPFO peak emerging
  - **Degrading** (HI=0.40): BPFO + 2×BPFO harmonics
  - **Critical** (HI=0.10): Broadband noise + high kurtosis

#### **F2: Bearing Inner Race Fault**

- **Component:** Spindle bearing
- **Criticality:** CRITICAL
- **Lead Time:** 1-2 weeks
- **Signature:** BPFI + sidebands @ vibration
- **Key Features:**
  - `BPFI_band_power` (calculated @ N_balls × RPM × (1 + d/D))
  - `BSF_band` (Ball Spin Frequency)
  - `accel_kurtosis` (impulse indicator)
- **Detection Challenge:** Inner race modulated by shaft rotation → sidebands

#### **F3: Spindle Imbalance**

- **Component:** Spindle assembly (chuck, drawbar, tool holder)
- **Criticality:** MEDIUM
- **Lead Time:** 1-3 weeks
- **Signature:** 1×RPM peak @ vibration (radial direction)
- **Key Features:**
  - `rpm_1x_peak` (synchronous with spindle speed)
  - `rpm_2x_peak` (secondary harmonic)
  - `phase_diff_xy` (X vs Y axis vibration phase)
- **Root Causes:** Unbalanced tool, loose chuck, bent shaft

#### **F4: Spindle Motor Overload**

- **Component:** Spindle motor (AC induction / servo)
- **Criticality:** HIGH
- **Lead Time:** 4-12 hours
- **Signature:** Current surge + temp rise + low-freq vibration
- **Key Features:**
  - `current_rms` (3-phase RMS)
  - `temp_slope` (bearing/motor housing temperature)
  - `low_freq_vibration` (<100 Hz structural vibration)
- **Triggers:** Excessive cutting forces, overload, inadequate cooling

#### **F5: Encoder Failure**

- **Component:** Spindle encoder (optical/magnetic)
- **Criticality:** MEDIUM
- **Lead Time:** 2-8 hours
- **Signature:** Position error + RPM jitter
- **Key Features:**
  - `position_error_std` (following error variance)
  - `rpm_jitter` (instantaneous RPM variance)
- **Common Causes:** Contamination, cable damage, bearing wear

#### **F6: Belt/Coupling Wear**

- **Component:** Spindle drive belt or flexible coupling
- **Criticality:** LOW
- **Lead Time:** 2-6 weeks
- **Signature:** Slip frequency @ vibration
- **Key Features:**
  - `slip_freq_peak` (motor RPM - spindle RPM)
  - `torque_ripple` (current modulation)
- **Progression:** Gradual efficiency loss → intermittent slip → failure

---

### **SUBSYSTEM: TOOL** (F7-F10)

#### **F7: Tool Breakage**

- **Component:** Cutting tool (endmill, drill, insert)
- **Criticality:** CRITICAL
- **Lead Time:** 0-1 minutes (sudden event)
- **Signature:** Sudden spike @ acoustic + vibration
- **Key Features:**
  - `acoustic_sudden_spike` (>20 kHz transient)
  - `accel_impulse` (shock impact)
  - `spectral_flux` (frequency content change)
- **Detection Window:** <500 ms for early intervention

#### **F8: Tool Wear (Critical)**

- **Component:** Cutting edge
- **Criticality:** HIGH
- **Lead Time:** 10-30 minutes
- **Signature:** Gradual rise @ cutting force + acoustic
- **Key Features:**
  - `acoustic_rms_trend` (upward trend)
  - `current_trend` (cutting force proxy)
  - `temp_trend` (workpiece/tool interface)
- **VB Threshold:** Flank wear >0.3 mm → critical

#### **F9: Tool Holder Looseness**

- **Component:** Tool holder (HSK, CAT, BT)
- **Criticality:** HIGH
- **Lead Time:** 5-20 minutes
- **Signature:** Chatter frequency @ vibration
- **Key Features:**
  - `chatter_freq` (tooth passing freq ± stiffness mode)
  - `accel_rms` (elevated baseline)
  - `spindle_rpm_mod` (modulation from runout)
- **Surface Quality Impact:** Poor finish, dimensional error

#### **F10: ATC (Automatic Tool Change) Jam**

- **Component:** ATC mechanism (carousel, gripper, pneumatic)
- **Criticality:** MEDIUM
- **Lead Time:** 0-30 seconds
- **Signature:** Hydraulic pressure drop + timeout
- **Key Features:**
  - `hydraulic_pressure` (ATC circuit pressure)
  - `atc_duration` (tool change cycle time)
  - `current_spike` (motor stall)
- **Failure Mode:** Gripper stuck, carousel jam, sensor fault

---

### **SUBSYSTEM: AXIS** (F11-F16)

#### **F11: X-Axis Servo Overload**

- **Component:** X-axis servo motor + drive
- **Criticality:** HIGH
- **Lead Time:** 2-6 hours
- **Signature:** Current surge + temp rise
- **Key Features:**
  - `X_current_rms` (3-phase RMS)
  - `X_temp` (motor winding temperature)
  - `X_position_error` (following error)
- **Root Causes:** Mechanical binding, inadequate lubrication, overload

#### **F12: Y-Axis Servo Overload**

- **Component:** Y-axis servo motor + drive
- **Criticality:** HIGH
- **Lead Time:** 2-6 hours
- **Signature:** Current surge + temp rise
- **Key Features:** (Same as F11 but for Y-axis)

#### **F13: Z-Axis Servo Overload**

- **Component:** Z-axis servo motor + drive
- **Criticality:** HIGH
- **Lead Time:** 2-6 hours
- **Signature:** Current surge + temp rise
- **Key Features:** (Same as F11 but for Z-axis)
- **Note:** Z-axis often has higher load (gravity + cutting force)

#### **F14: Ball Screw Wear (X/Y/Z)**

- **Component:** Ball screw (any axis)
- **Criticality:** MEDIUM
- **Lead Time:** 4-8 weeks
- **Signature:** Position error increase + vibration
- **Key Features:**
  - `position_error_trend` (gradual drift)
  - `backlash` (reverse direction position loss)
  - `accel_peaks` (ball recirculation impacts)
- **Wear Indicators:** Increased following error, stick-slip motion

#### **F15: Linear Guide Contamination**

- **Component:** Linear guide rail + carriage
- **Criticality:** LOW
- **Lead Time:** 2-4 weeks
- **Signature:** Friction increase + stick-slip
- **Key Features:**
  - `current_ripple` (torque variation)
  - `velocity_jitter` (inconsistent velocity)
  - `accel_spikes` (sudden releases)
- **Contamination Sources:** Coolant, chips, dust

#### **F16: Axis Position Error**

- **Component:** Feedback system (encoder, scale)
- **Criticality:** MEDIUM
- **Lead Time:** 1-4 hours
- **Signature:** Following error increase
- **Key Features:**
  - `following_error` (commanded vs actual)
  - `contour_error` (multi-axis path deviation)
  - `position_std` (repeatability variance)
- **Causes:** Encoder failure, thermal drift, structural deflection

---

### **SUBSYSTEM: COOLANT** (F17-F19)

#### **F17: Coolant Pump Failure**

- **Component:** Coolant pump (centrifugal/gear)
- **Criticality:** MEDIUM
- **Lead Time:** 10-30 minutes
- **Signature:** Rapid temp rise + cutting force increase
- **Key Features:**
  - `temp_rise_rate` (workpiece/tool temp)
  - `flow_rate_drop` (flow sensor)
  - `pressure_drop` (supply pressure)
- **Secondary Effects:** Tool wear acceleration, poor chip evacuation

#### **F18: Coolant Flow Blockage**

- **Component:** Coolant nozzle, filter, hose
- **Criticality:** LOW
- **Lead Time:** 20-60 minutes
- **Signature:** Gradual temp rise + pressure increase
- **Key Features:**
  - `temp_trend` (slow upward drift)
  - `pressure_rise` (upstream of blockage)
  - `flow_variance` (turbulent flow)
- **Common Causes:** Chip accumulation, filter clogging

#### **F19: Coolant Contamination**

- **Component:** Coolant fluid (emulsion, neat oil)
- **Criticality:** LOW
- **Lead Time:** 1-7 days
- **Signature:** Cutting quality degradation
- **Key Features:**
  - `pH_level` (acidic/alkaline shift)
  - `viscosity` (breakdown indicator)
  - `conductivity` (concentration drift)
- **Detection:** Requires periodic fluid sampling

---

### **SUBSYSTEM: HYDRAULIC** (F20-F22)

#### **F20: Hydraulic Pressure Drop**

- **Component:** Hydraulic pump (ATC, clamping)
- **Criticality:** HIGH
- **Lead Time:** 5-15 minutes
- **Signature:** Pressure sensor reading drop
- **Key Features:**
  - `pressure_mean` (circuit pressure)
  - `pressure_variance` (instability)
  - `flow_rate` (pump output)
- **Failure Impacts:** ATC failure, workpiece unclamping

#### **F21: Hydraulic Leak**

- **Component:** Hydraulic hose, seal, fitting
- **Criticality:** MEDIUM
- **Lead Time:** 1-4 hours
- **Signature:** Gradual pressure loss + oil level drop
- **Key Features:**
  - `pressure_trend` (slow decay)
  - `oil_level` (reservoir level)
  - `pump_current` (increased load)
- **Visual Inspection:** Oil puddles, wet fittings

#### **F22: Hydraulic Valve Stuck**

- **Component:** Solenoid valve (directional control)
- **Criticality:** MEDIUM
- **Lead Time:** 0-10 minutes
- **Signature:** Response delay + pressure spike
- **Key Features:**
  - `response_time` (command → action delay)
  - `pressure_spike` (blocked flow)
  - `valve_current` (solenoid coil current)
- **Causes:** Contamination, wear, electrical fault

---

### **SUBSYSTEM: POWER** (F23-F24)

#### **F23: Power Supply Voltage Fluctuation**

- **Component:** Power supply unit (AC-DC converter, UPS)
- **Criticality:** HIGH
- **Lead Time:** 0-30 seconds
- **Signature:** Voltage variance + current spikes
- **Key Features:**
  - `voltage_std` (line voltage variance)
  - `voltage_sag_count` (transient dips)
  - `current_harmonics` (THD)
- **Grid Issues:** Brownouts, transients, EMI

#### **F24: Phase Imbalance / THD**

- **Component:** 3-phase power distribution
- **Criticality:** MEDIUM
- **Lead Time:** 1-10 minutes
- **Signature:** Phase current imbalance + THD increase
- **Key Features:**
  - `phase_imbalance` (max phase diff / avg)
  - `THD` (Total Harmonic Distortion %)
  - `negative_sequence` (unbalanced component)
- **Motor Impact:** Overheating, torque ripple, efficiency loss
- **Threshold:** THD >5%, imbalance >10%

---

## 📊 Class Distribution (50 Hours Dataset)

| Class     | Hours | Percentage | Subsystem  | Notes                          |
|-----------|-------|------------|------------|--------------------------------|
| HEALTHY   | 25.0  | 50.0%      | -          | Normal operation baseline      |
| F1-F6     | 8.0   | 16.0%      | SPINDLE    | Bearing, imbalance, motor, encoder, belt |
| F7-F10    | 6.0   | 12.0%      | TOOL       | Breakage, wear, looseness, ATC |
| F11-F16   | 8.0   | 16.0%      | AXIS       | Servo, screw, guide, position  |
| F17-F19   | 4.0   | 8.0%       | COOLANT    | Pump, blockage, contamination  |
| F20-F22   | 4.0   | 8.0%       | HYDRAULIC  | Pressure, leak, valve          |
| F23-F24   | 3.0   | 6.0%       | POWER      | Voltage, THD                   |

---

## 🚀 Feature Engineering Requirements

### **Spindle Features (F1-F6)**

```python
[
    "BPFO_band", "BPFI_band", "BSF_band", "FTF_band",
    "rpm_1x", "rpm_2x", "rpm_3x",
    "envelope_spectrum_kurt", "accel_rms", "accel_peak",
    "current_rms", "temp_slope", "rpm_jitter"
]
```

### **Tool Features (F7-F10)**

```python
[
    "acoustic_rms", "acoustic_peak", "spectral_flux",
    "accel_impulse", "chatter_freq", "surface_roughness_proxy",
    "cutting_force_trend", "temp_trend"
]
```

### **Axis Features (F11-F16)**

```python
[
    "X_current", "Y_current", "Z_current",
    "X_temp", "Y_temp", "Z_temp",
    "X_pos_error", "Y_pos_error", "Z_pos_error",
    "backlash", "velocity_jitter", "accel_spikes"
]
```

### **Coolant/Hydraulic/Power Features (F17-F24)**

```python
[
    "coolant_flow", "coolant_pressure", "coolant_temp",
    "hydraulic_pressure", "oil_level", "valve_response_time",
    "voltage_std", "current_harmonics", "THD", "phase_imbalance"
]
```

---

## 🎯 Success Criteria

- **Per-Class Recall:** ≥0.80 for all 24 classes
- **Weighted F1-Score:** ≥0.88
- **Critical Faults (F2, F7, F11-F13, F20, F23):** Recall ≥0.95
- **RUL MAE:** ≤20 hours for critical stage
- **Inference Latency:** <100 ms per 2048-sample window

---

## 📚 References

1. **Bearing Diagnostics:** Randall & Antoni (2011) - Rolling Element Bearing Diagnostics
2. **Tool Monitoring:** Teti et al. (2010) - Advanced Monitoring of Machining Operations
3. **CNC Taxonomy:** ISO 14649-10 (Process data for CNC)
4. **Predictive Maintenance:** Kumar et al. (2023) - CNN-BiLSTM for Multi-Fault Diagnosis

---

**Document Version:** 2.2  
**Author:** Eren Aydemir  
**Last Updated:** 2025-11-29  
**Status:** ✅ READY FOR IMPLEMENTATION

