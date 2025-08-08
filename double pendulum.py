import sys
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

#이걸 이용해 애니메이션 제작이 가능
from matplotlib.animation import FuncAnimation
import random

theta_1_0 = 180
theta_1_dot_0 = 0
theta_2_0 = 0
theta_2_dot_0 = 0

m1, m2 = 1, 1
L1, L2 = 10, 5

#상태 변수 설정
z = np.array([theta_1_0, theta_1_dot_0, theta_2_0, theta_2_dot_0], dtype=float)

g = 9.81
h = 0.1

#시간 설정
t = 0.0
dt = 0.002
frame_dt = 0.016
sub_steps = int(frame_dt / dt)

#matplotlib 설정
fig = plt.figure()
ax = plt.axes()

#선과 점 세팅
#좌표는 계산 후 정해줄거라 우선 비워둔 상태로 초기화만 하는 거임
r = 0.2
line1, = ax.plot([], [], lw=2, c='k')
line2, = ax.plot([], [], lw=2, c='k')
bob1, = ax.plot([], [], 'o', ms=8)
bob2, = ax.plot([], [], 'o', ms=8)

#비율 일정하게 정하는 것.
#plt로 할 땐 plt.xlim 이런 식으로 해야 하는데 axes 단위에서 할 땐 set_ 이라는 걸 붙여서 메소드를 씀
ax.set_xlim(-L1-L2-r, L1+L2+r)
ax.set_ylim(-L1-L2-r, L1+L2+r) 
#axes의 가로축과 세로축의 단위 길이 비율을 설정하는 메소드
#aspect = 'equal'이면 x, y의 1단위 길이가 같아짐.
ax.set_aspect('equal', adjustable='box')
#축 안 보이게 하는 거
ax.axis('off')

#끝 진자가 지나간 좌표를 저장하고 그릴 수 있도록 설정하는 거
trail_len = 300
trail_x, trail_y = [], []
trail, = ax.plot([], [], lw=1)

#기울기 함수
def f(z):
    theta1, theta1_dot, theta2, theta2_dot = z

    #우선 연산에 필요한 것들 미리 계산하기
    #이것들도 세타1,2에 따라 변하기 때문에 매번 계산해줘야 함.
    determinant_M = (m1 + m2)*L1*L2 - m2*L1*L2*(np.cos(theta1 - theta2))
    b1 = -m2 * L2 * (theta2_dot ** 2) * np.sin(theta1 - theta2) - (m1 + m2) * g * np.sin(theta1)
    b2 = L1 * (theta1_dot ** 2) * np.sin(theta1 - theta2) - g * np.sin(theta2)

    theta1_ddot = (b1*L2 - b2 * m2 * L2 * np.cos(theta1 - theta2)) / determinant_M
    theta2_ddot = ((m1 + m2) * L1 * b2 - b1 * L1 * np.cos(theta1 - theta2)) / determinant_M

    return np.array([theta1_dot, theta1_ddot, theta2_dot, theta2_ddot], dtype=float)

#Runge_Kutta 4차 계산
def runge_kutta(z):
    k1 = f (z)
    k2 = f (z + (h / 2) * k1)
    k3 = f (z + (h / 2) * k2)
    k4 = f (z + (h) * k3)

    return z + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)

#xy변환기
def xy_cordinate_transform(z):
    theta1, theta1_dot, theta2, theta2_dot = z

    x1 = L1 * np.sin(theta1)
    x2 = L1 * np.sin(theta1) + L2 * np.sin(theta2)
    y1 = L1 * np.cos(theta1)
    y2 = L1 * np.cos(theta1) + L2 * np.cos(theta2)

    return np.array([x1, x2, -y1, -y2], dtype=float)

def update(num):
    global z, t
    global trail_x, trail_y

    #polar 좌표계를 xy로 변환
    x1, x2, y1, y2 = xy_cordinate_transform(z)
    
    #계산된 좌표대로 선이랑 점 그리기 
    line1.set_data([0, x1], [0, y1])
    line2.set_data([x1, x2], [y1, y2])
    bob1.set_data([x1], [y1])
    bob2.set_data([x2], [y2])

    # 궤적 그리기
    trail_x.append(x2); trail_y.append(y2)
    if len(trail_x) > trail_len:
        # -인덱스의 의미는 뒤에서부터 참조한다는 의미임
        # 즉 -1은 맨 마지막 참조를 의미
        # -300이므로 뒤에서 300번째부터 마지막꺼까지 남긴다는 것.
        trail_x = trail_x[-trail_len:]
        trail_y = trail_y[-trail_len:]
    #각 좌표에 있는 점 모두 그리기
    trail.set_data(trail_x, trail_y)

    #Runge_kutta로 다음 세타 각 계산산
    z = runge_kutta(z)

anim = FuncAnimation(fig, update, interval = 10, blit=False)

plt.show()
