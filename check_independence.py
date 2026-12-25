# Lemma 2: the four matrices of Theorem 3 are linearly independent already at n = 6 (needs mpmath)
from mpmath import mp, mpf, gamma, cos, pi, diff, matrix, svd_r, quad, inf
mp.dps=60
def g(q,k):            # Fourier integral of |w|^q |1-e^{iw}|^4 at lag k
    q=mpf(q)+mpf(10)**-25; s=-q-1; C=2*gamma(q+1)*cos(pi*(q+1)/2)
    return C*sum(c*abs(mpf(k+d))**s for d,c in zip(range(-2,3),(1,-4,6,-4,1)) if k+d!=0)
def dg(q,k): h=mpf(10)**-12; return (g(q+h,k)-g(q-h,k))/(2*h)
mp.dps=60
# check against quadrature, q=-1.6, k=1
q=mpf('-1.6'); mp.dps=20
I=2*quad(lambda w:w**q*(2-2*cos(w))**2*cos(w),[0,1]+[pi*j for j in range(1,400)]); print('quadrature',I,'closed',g(q,1)); mp.dps=60
worst=None
for a in ['0.3','0.6','0.8','0.95','1']:
  for H in ['0.1','0.3','0.5','0.7','0.85','0.95']:
    a_,H_=mpf(a),mpf(H)
    if a_+H_<=1: continue
    p=1-2*H_-2*a_
    F=[lambda k:g(p,k),lambda k:dg(p,k)]+([lambda k:g(p-a_,k),lambda k:dg(p-a_,k)] if a_<1 else [lambda k:g(p-1,k),lambda k:g(p-2,k)])
    A=matrix(4,4)                   # n=6: lags 0..3
    for j,f in enumerate(F):
        v=[f(k) for k in range(4)]; m=max(abs(x) for x in v)
        for k in range(4): A[k,j]=v[k]/m
    s=svd_r(A,compute_uv=False); r=s[3]/s[0]
    print(a,H,mp.nstr(r,3))
