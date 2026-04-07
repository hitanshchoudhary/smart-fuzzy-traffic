import cv2
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import time



density = ctrl.Antecedent(np.arange(0, 101, 1), 'density')
green_time = ctrl.Consequent(np.arange(0, 61, 1), 'green_time')

density['low'] = fuzz.trimf(density.universe, [0, 0, 40])
density['medium'] = fuzz.trimf(density.universe, [20, 50, 80])
density['high'] = fuzz.trimf(density.universe, [60, 100, 100])

green_time['short'] = fuzz.trimf(green_time.universe, [0, 0, 20])
green_time['normal'] = fuzz.trimf(green_time.universe, [10, 30, 50])
green_time['long'] = fuzz.trimf(green_time.universe, [40, 60, 60])

rule1 = ctrl.Rule(density['low'], green_time['short'])
rule2 = ctrl.Rule(density['medium'], green_time['normal'])
rule3 = ctrl.Rule(density['high'], green_time['long'])

traffic_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
traffic_sim = ctrl.ControlSystemSimulation(traffic_ctrl)



cap = cv2.VideoCapture(0)
prev_frame = None

print("🚦 SMART TRAFFIC SYSTEM STARTED 🚦")
print("Press 'q' to exit\n")

last_time = time.time()

# 🔥 IMPORTANT: Motion Threshold
MOTION_THRESHOLD = 1000000   # increase if still noisy



while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if prev_frame is not None:
        diff = cv2.absdiff(prev_frame, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        motion_score = np.sum(thresh)

        # 🚨 Ignore small movements
        if motion_score < MOTION_THRESHOLD:
            density_value = 0
        else:
            density_value = int(motion_score / 300000)
            density_value = min(density_value, 100)

        # Run every 3 seconds
        if time.time() - last_time > 3:
            traffic_sim.input['density'] = density_value
            traffic_sim.compute()

            green = traffic_sim.output['green_time']

            print("\n==========================")
            print(f"🚗 Density: {density_value}")
            print("🔴 RED")
            time.sleep(1)

            print("🟡 YELLOW")
            time.sleep(1)

            print(f"🟢 GREEN for {green:.2f} sec")
            print("==========================")

            last_time = time.time()

        cv2.putText(frame, f"Density: {density_value}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    prev_frame = gray

    cv2.imshow("Traffic Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()