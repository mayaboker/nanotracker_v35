# Lesson 18 — Cascaded control architectures and Acro concepts

## Objectives
Understand nested feedback loops, bandwidth separation, saturation and interface contracts.

## Theory
A cascade separates a fast inner process from a slower outer process. The outer controller requests a quantity that the inner controller regulates. This is useful when an inner loop can reject disturbances more rapidly than the outer loop can observe them.

```text
Reference -> outer controller -> inner reference -> inner controller -> plant
                  ^                                     ^               |
                  |                                     |               |
                  +---------- outer measurement --------+---------------+
                                                        inner measurement
```

The diagram is conceptual: the two feedback signals need not be the same. A laboratory motor is a familiar example: position feedback can surround an existing speed controller. A first-order closed inner loop can be represented by $\tau\dot v+v=r$. Its step response is $v(t)=r(1-e^{-t/\tau})$ for zero initial state. Bandwidth separation is an engineering approximation, not a guarantee of stability.

An Acro flight controller typically regulates angular rate rather than absolute attitude. It does not inherently provide position or altitude hold. The exact behavior, limits and interface are configuration-dependent. This lesson does not specify flight commands or an airframe controller.

## Worked example
For a bench motor with a 0.2 s inner-loop time constant, after 0.2 s a unit step reaches 63.2% of the request; after 0.6 s it reaches 95.0%. An outer model that assumes instantaneous response therefore introduces prediction error.

## Python lab — bench motor step response
```python
import numpy as np
t = np.linspace(0,1,101)
v = 1-np.exp(-t/.2)
assert np.isclose(v[20],1-np.exp(-1))
print(v[20],v[60])
```

## Exercises and solutions
1. Why retain an existing validated inner loop? **Answer:** it encapsulates fast dynamics and disturbance rejection.
2. Does a stable inner loop guarantee a stable cascade? **Answer:** no; outer feedback and delays can destabilize the interconnection.
3. What if an inner request saturates? **Answer:** the realized response differs from the outer controller's assumption; integrator windup or prediction errors may follow.

## Completion criteria
Explain a cascade using the motor example and distinguish rate regulation, attitude regulation and altitude regulation. Actual flight-controller timing and behavior remain outside this lab.

