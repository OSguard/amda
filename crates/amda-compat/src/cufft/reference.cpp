// Test only. Independent long-double DFT for one or more row-major axes.
#include <cmath>
#include <complex>
#include <vector>
extern "C" void reference(const double *x,double *y,int a,int b,int n) {
    using C=std::complex<long double>;
    std::vector<C> roots(a*b*n);
    for(int i=0;i<a*b*n;i++)
        roots[i]=std::polar(1.L,-2*acosl(-1.L)*i/(a*b*n));
    for(int k=0;k<a*b*n;k++){
        C acc{};
        for(int j=0;j<a*b*n;j++){
            long long phase=1LL*(k%n)*(j%n)*a*b+1LL*(k/n%b)*(j/n%b)*a*n
                            +1LL*(k/n/b)*(j/n/b)*b*n;
            acc+=C(x[2*j],x[2*j+1])*roots[phase%(a*b*n)];
        }
        y[2*k]=acc.real();
        y[2*k+1]=acc.imag();
    }
}
