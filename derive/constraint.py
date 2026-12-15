import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # intermediate files are written next to the scripts
sys.path.insert(0, HERE); os.chdir(HERE)
import pickle, sympy as sp, ptansatz as pt
red=pickle.load(open('pt_radial.pkl','rb'))['red']
tau=pt.tau; F=pt.F
names2=['A','p','X','g','a']
sec=[sp.Derivative(F[n],(tau,2)) for n in names2]
E=['E00','E44','E55','E77','E99','E57']
Mx=sp.Matrix([[sp.simplify(sp.diff(red[e],s)) for s in sec] for e in E])
print(Mx)
ns=Mx.T.nullspace()
print('nullspace dim', len(ns))
c=[sp.simplify(x) for x in ns[0]]
print('combination:', dict(zip(E,c)))
Ham=sp.simplify(sum(ci*red[e] for ci,e in zip(c,E)))
print('has 2nd derivs:', [n for n in pt.names if Ham.has(sp.Derivative(F[n],(tau,2)))])
pickle.dump({'Ham':Ham,'comb':dict(zip(E,c))},open('pt_constraint.pkl','wb'))
