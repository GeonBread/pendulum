import matplotlib.pyplot as plt
from matplotlib.patches import Circle

#FuncAnimation으로 애니메이션 구축 가능
from matplotlib.animation import FuncAnimation

import numpy as np

g = 9.81
L = 5
t = 0

#초기 조건 (ic_1이 세타, ic_2가 속도에 대한 초기 조건임)
theta_0 = 2
theta_dot_0 = 0

#Runge_kutta (4차) 방법에 사용할 변수 정의, 초기값 대입
z = np.array([theta_0, theta_dot_0], dtype=float)

numerical_theta = theta_0
numerical_z = theta_dot_0
h = 0.05

#세타 각
w_n = np.sqrt(g / L)
alpha = np.arctan(theta_dot_0 / (w_n * theta_0))
A = theta_0 / np.cos(alpha)

theta = A * np.cos(w_n * t - alpha)
x = -L * np.sin(theta)
y = -L * (1 - np.cos(theta))

# 빈 캔버스 생성
fig, ax = plt.subplots(1, 2)

line1, = ax[0].plot([], [], lw=4, c='k')
line2, = ax[1].plot([], [], lw=4, c='b')
bob1, = ax[0].plot([], [], 'o', ms = 8)
bob2, = ax[1].plot([], [], 'o', c='b', ms = 8)

#비율 고정하기
for a in ax:    
    a.set_xlim(-L, L)
    a.set_ylim(-L, L) 
    a.set_aspect('equal', adjustable='box')
    a.axis('off')

def f(z):
    #z에 들어간 건 순서대로 theta_0, theta_dot_0이다.
    theta, theta_dot = z
    #theta = theta_0, theta_dot_0 = theta_dot_0
    theta_ddot = - (g / L) * np.sin(theta)

    return np.array([theta_dot, theta_ddot], dtype=float)

def runge_kutta (z):
    #z에 들어간 건 순서대로 theta_0, theta_dot_0이다.
    #k1은 순서대로 theta_dot, theta_ddot
    k1 = f(z)
    k2 = f(z + (h / 2) * k1)
    k3 = f(z + (h / 2) * k2)
    k4 = f(z + (h) * k3)
    
    return z + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)

def xy_coordinate_transform(z):
    theta, theta_dot = z
    x = L * np.sin(theta)
    y = -L * (np.cos(theta))

    return x, y

#잘못된 사례
#벡터로 계산하면 훨씬 간단하면서도 계산이 꼬이지가 않음.
def Runge_kutta_4 (numerical_theta, numerical_z):
    #세타 도트에 관한 변화율이 들어가 있는 거고
    k1_z = numerical_z
    k2_z = numerical_z + (h / 2) * k1_z
    k3_z = numerical_z + (h / 2) * k2_z
    k4_z = numerical_z + (h) * k3_z
    
    #세타 투도트에 관한 변화율이 들어가 있는 거고고
    k1_theta = -(g / L) * np.sin(numerical_theta)
    k2_theta = -(g / L) * np.sin(numerical_theta + (h / 2) * k1_theta)
    k3_theta = -(g / L) * np.sin(numerical_theta + (h / 2) * k2_theta)
    k4_theta = -(g / L) * np.sin(numerical_theta + (h) * k3_theta)

    next_z = numerical_z + (h / 6) * (k1_z + 2*k2_z + 2*k3_z + k4_z)
    next_theta = numerical_theta + (h / 6) * (k1_theta + 2*k2_theta + 2*k3_theta + k4_theta)
    return (next_theta, next_z)

def runge_kutta_test(theta, theta_dot):
    #theta에는 numerical_theta = theta_0
    #theta_dot에는 numercial_z = theta_dot_0
    k1_theta_dot = theta_dot
    k1_theta_ddot = -(g / L) * np.sin(theta)

    k2_theta_dot = theta_dot + (h / 2) * k1_theta_ddot
    k2_theta_ddot = -(g / L) * np.sin(theta + (h / 2) * k1_theta_dot)

    k3_theta_dot = theta_dot + (h / 2) * k2_theta_ddot
    k3_theta_ddot = -(g / L) * np.sin(theta + (h / 2) * k2_theta_dot)

    k4_theta_dot = theta_dot + (h) * k3_theta_ddot
    k4_theta_ddot = -(g / L) * np.sin(theta + (h) * k3_theta_dot)

    next_theta = theta + (h / 6) * (k1_theta_dot + 2*k2_theta_dot + 2*k3_theta_dot + k4_theta_dot)
    next_theta_dot = theta + (h / 6) * (k1_theta_ddot + 2*k2_theta_ddot + 2*k3_theta_ddot + k4_theta_ddot)
    
    return (next_theta, next_theta_dot)

#업데이트 함수
def update(num):
    global z, t
    t += h

    #해석적 방법으로 구한 해
    theta = A * np.cos(w_n * t - alpha)
    x = L * np.sin(theta)
    y = -L * (np.cos(theta))

    line1.set_data([0, x], [0, y])
    bob1.set_data([x], [y])
    
    #Runge Kutta
    x, y = xy_coordinate_transform(z)
    line2.set_data([0, x], [0, y])
    bob2.set_data([x], [y])
    z = runge_kutta(z)

    # #롱게-쿠타 (수치적)
    # # nu_theta = A * np.cos(w_n * t - alpha)
    # nu_x = L * np.sin(numerical_theta)
    # nu_y = -L * (np.cos(numerical_theta))
    # line2.set_data([0, nu_x], [0, nu_y])
    # bob2.set_data([nu_x], [nu_y])
    # # numerical_theta, numerical_z = Runge_kutta_4(numerical_theta, numerical_z)

    # #numerical_theta에 들어간 초기값은 theta_0
    # #numberical_z에 들어간 초기값은 theta_dot_0임
    # #z에 들어간 건 순서대로 theta_0, theta_dot_0이다.
    # # numerical_theta, numerical_z = runge_kutta_test(numerical_theta, numerical_z)

anim = FuncAnimation(fig, update, interval = 1)

plt.show()
