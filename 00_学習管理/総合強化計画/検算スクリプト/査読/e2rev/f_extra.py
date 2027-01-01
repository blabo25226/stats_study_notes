"""E2査読F: housekeeping熱の等式（生成作用素の恒等式）、弱摩擦のエネルギー拡散、2次元Eyring-Kramers の外挿"""
import numpy as np, sympy as sp
from scipy.integrate import quad
# E[exp(-∫w∘dX)] の後退作用素を定数1に作用: -b w + D(w^2 - w')。w=v/D, v=b+D phi', v'=v phi'（定常性）
x = sp.symbols('x'); D = sp.symbols('D', positive=True); v = sp.Function('v')(x); ph = sp.Function('ph')(x)
b = v-D*sp.diff(ph, x); w = v/D
print('housekeeping 恒等式 残差:', sp.simplify((-b*w+D*(w**2-sp.diff(w, x))).subs(sp.diff(v, x), v*sp.diff(ph, x))))
# 全エントロピー（定常）: w=F/T=b/D, 終端重み e^{phi}... 定常IFT: L_w^dagger 形 -> g=p_ss が保存: -(b)'... を直接
# 弱摩擦: E in (-1/4,0), 井戸 x in (-sqrt(1+s),-sqrt(1-s)), s=sqrt(1+4E), 2乗の変数 y=x^2
def IT(E):
    s = np.sqrt(1+4*E)
    # x^2 = 1 + s cos th : v^2 = 2(E-U) = s^2 sin^2 th /2, dx = -s sin th/(2x) dth
    I = 2*quad(lambda t: s*np.sin(t)/np.sqrt(2)*s*np.sin(t)/(2*np.sqrt(1+s*np.cos(t))), 0, np.pi)[0]
    T = 2*quad(lambda t: 1/(np.sqrt(2)*np.sqrt(1+s*np.cos(t))), 0, np.pi, limit=200)[0]
    return I, T
kT = .05; Es = -.25+.25*np.linspace(0, 1, 1501)[1:]**2; Es[-1] = -1e-9
A = np.array([IT(E) for E in Es]); I, T = A.T
f = T*np.exp(-(Es+.25)/kT); cum = np.concatenate([[0], np.cumsum((f[1:]+f[:-1])/2*np.diff(Es))])+f[0]*(Es[0]+.25)
r = np.exp((Es+.25)/kT)/(kT*I)*cum
tau_g = np.sum((r[1:]+r[:-1])/2*np.diff(Es))+r[0]*(Es[0]+.25)   # tau*gamma（底から）
weak = 2*np.pi/np.sqrt(2)*np.exp(5)*kT/(4/3)
print('I(0)=', I[-1], ' エネルギー拡散の厳密 gamma*tau =', tau_g, ' 弱摩擦公式 gamma*tau =', weak, ' 比', tau_g/weak)
for g, sim, mm in ((.02, 2878.6, 2270.7), (.005, 9624.1, 6694.8), (.002, 20512.8, 14967.7)):
    print(f'  gamma={g}: sim {sim}, MM×(有限障壁の比) = {mm*tau_g/weak:.0f}')
