import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt

class RCEnvironment(gym.Env):
    def __init__(self):
        super(RCEnvironment, self).__init__()

        self.R = 1.0
        self.C = 1.0
        self.tau = self.R * self.C
        self.dt = 0.1

        self.action_space = spaces.Box(low=0.0, high=5.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=5.0, shape=(1,), dtype=np.float32)

        self.state = None
        self.t = 0.0

        self.fig = None
        self.ax = None
        
        # **เพิ่มตัวแปรสำหรับเก็บข้อมูลกราฟ**
        self.vc_line = None
        self.vin_line = None
        self.x_data = []
        self.y_vc_data = []
        self.y_vin_data = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        initial_voltage = self.observation_space.sample()
        self.state = initial_voltage
        self.t = 0.0
        info = {}
        
        # **รีเซ็ตข้อมูลทั้งหมด**
        self.x_data = [self.t]
        self.y_vc_data = [self.state[0]]
        self.y_vin_data = [0.0] # ตั้งค่าแรงดันขาเข้าเริ่มต้นเป็น 0.0
        
        return self.state, info

    def step(self, action):
        V_in = action[0]
        Vc = self.state[0]
        next_Vc = Vc + self.dt * (V_in - Vc) / self.tau

        self.state = np.array([next_Vc], dtype=np.float32)
        self.t += self.dt

        target_voltage = 3.0
        reward = -abs(next_Vc - target_voltage)

        terminated = abs(next_Vc - target_voltage) < 0.1
        truncated = False

        info = {}
        
        # **เก็บข้อมูลใหม่**
        self.x_data.append(self.t)
        self.y_vc_data.append(self.state[0])
        self.y_vin_data.append(V_in)
        
        return self.state, reward, terminated, truncated, info

    def render(self, mode='human'):
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(8, 6))
            self.ax.set_title("RC Circuit Voltage and Action over Time")
            self.ax.set_xlabel("Time (s)")
            self.ax.set_ylabel("Voltage (V)")
            self.ax.set_ylim(0, 5.5)
            self.ax.grid(True)
            
            # **สร้างกราฟ 2 เส้น**
            self.vc_line, = self.ax.plot(self.x_data, self.y_vc_data, 'b-', label="Capacitor Voltage (Vc)")
            self.vin_line, = self.ax.plot(self.x_data, self.y_vin_data, 'g--', label="Input Voltage (Vin)")
            self.target_line = self.ax.axhline(y=3.0, color='r', linestyle='--', label="Target Voltage")
            self.ax.legend()
        
        # **อัปเดตกราฟทั้ง 2 เส้น**
        self.vc_line.set_xdata(self.x_data)
        self.vc_line.set_ydata(self.y_vc_data)
        self.vin_line.set_xdata(self.x_data)
        self.vin_line.set_ydata(self.y_vin_data)
        
        self.ax.relim()
        self.ax.autoscale_view()
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        plt.pause(0.001)

    def close(self):
        if self.fig:
            plt.close(self.fig)