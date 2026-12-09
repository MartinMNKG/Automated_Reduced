import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from GA.Tools import get_factor_dim_ln
import cantera as ct
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib 
matplotlib.use('Agg')

gas_A = ct.Solution("data/reduced.yaml")
gas_B = ct.Solution("data/STEC_B.yaml")


_,list_a = get_factor_dim_ln(gas_A)
_,list_b = get_factor_dim_ln(gas_B)

a = np.array(list_a)
b = np.array(list_b)

diff = b - a

plt.figure()
plt.plot(diff, '.', markersize=3)
plt.axhline(0, color='k', lw=0.5)
plt.xlabel("Indice du paramètre Arrhenius")
plt.ylabel("Δ paramètre (B - A)")
plt.title("Différence des paramètres Arrhenius")
plt.savefig("diff.png")

variation = 0.1
a_p10 = [i*(1+variation) for i in a]
a_m10 =[i*(1-variation) for i in a]

b_p10 = [i*(1+variation) for i in b]
b_m10 =[i*(1-variation) for i in b]


a_A = np.array(a[0::3])
a_b = np.array(a[1::3])
a_E = np.array(a[2::3])


b_A = np.array(b[0::3])
b_b = np.array(b[1::3])
b_E = np.array(b[2::3])


fig = plt.figure(figsize=(7,6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(a_A, a_b, a_E, s=5,label="Parameters scheme A")
ax.scatter(b_A, b_b, b_E, s=5,label = "Parameters scheme B")

ax.set_xlabel('ln(A)')
ax.set_ylabel('b')
ax.set_zlabel('E_a')

ax.set_title('Espace Arrhenius du mécanisme')
plt.savefig("Espace.png")