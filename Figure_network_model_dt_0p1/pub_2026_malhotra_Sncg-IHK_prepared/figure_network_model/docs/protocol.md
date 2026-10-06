# Original Figure protocol (dt = 0.1)

The model uses PYR, CCK and PV populations with logistic activation `1 / (1 + exp(-10*u))`, threshold zero, rate constants 0.5, 0.8 and 1, and maximum rates 30, 40 and 45. Noise parameter D=0.001 for all populations. Fixed weights are PV→PYR=-0.06, PYR→PV=0.03 and PV→PV=-0.03; other fixed connections are zero. BiC is omitted because its connections are zero in these panels.

The two scanned inhibitory weights are PV→CCK from -0.02 to 0 and CCK→PYR from -0.12 to 0, each with 50 values. Plot axes display absolute weights.

Each trajectory starts at zero, contains 100 samples and performs 99 Euler updates at dt=0.1. The delay is five sample indices, with zero prehistory. PYR receives the original indexed input `2*sin(6.23*(t-5))`, where t is the integer update index. Mean PYR activity includes every sample, including startup.

The PYR noise is inside the original drift multiplier: `dt*alpha_pyr*sqrt(2*alpha_pyr*D*dt)*Z`. CCK and PV noise are outside that multiplier: `sqrt(2*alpha*D*dt)*Z`. This placement is deliberately preserved. Independent normal increments are generated for each population and update using the configured reproducible seed.

Control uses i_pyr=0.5; Seizure uses i_pyr=4. CCK stimulation uses i_cck=5. Unstimulated PV input is -0.3. NO Stim CCK input -0.1 is inferred from source comments. Stimulated PV values for F/I are unknown and must be supplied from the original Figure settings. See the configuration for each panel's inputs and provenance.

The historical seed is unknown; this package preserves the equations and recorded/inferred inputs but cannot reproduce the original random realization exactly. Colour limits affect display only and never rescale saved activity values.
