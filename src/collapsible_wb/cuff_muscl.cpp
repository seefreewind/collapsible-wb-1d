// Standalone homogeneous sleeve. Static-pressure hydrostatic reconstruction.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
using std::abs;
using std::max;
using std::min;
namespace {
struct State { double a,q; };
struct Wall { double pressure, pi, c2; };
Wall law(double a) {
    double r=1/std::sqrt(a), inv=r/a, a2=a*a, a4=a2*a2, power=a4*a4*a2;
    return {power-inv, (10./11)*a*power-3*r+23./11, 10*power+1.5*inv};
}
double invert(double target,double guess) {
    double a=guess;
    for(int j=0;j<14;++j) {
        Wall w=law(a);
        double da=(target-w.pressure)*a/w.c2;
        if(abs(da)<2.e-15*a) return a;
        a+=std::clamp(da,-.5*a,.5*a);
    }
    if(abs(law(a).pressure-target)>1e-11*(1+abs(target)))
        return std::numeric_limits<double>::quiet_NaN();
    return a;
}
double slope(double l,double r) {
    if(l*r<=0) return 0.;
    return std::copysign(min({2*abs(l),2*abs(r),.5*abs(l+r)}),l);
}
double speed(State u) { return abs(u.q/u.a)+std::sqrt(law(u.a).c2); }
State physical(State u) { return {u.q,u.q*u.q/u.a+law(u.a).pi}; }
State llf(State l,State r) {
    double d=max(speed(l),speed(r));
    State x=physical(l), y=physical(r);
    return {.5*(x.a+y.a-d*(r.a-l.a)),.5*(x.q+y.q-d*(r.q-l.q))};
}
double shape(double x) {
    double s=std::sin(3.141592653589793*x);
    return 48*s*s*s*s*s*s;
}
struct Sleeve {
    int n,order;
    std::vector<double> e,b,p,source;
    std::vector<State> left,right;
    Sleeve(int count,int degree):n(count),order(degree),e(n),b(n+1),p(n),source(n),left(n),right(n) {
        for(int i=0;i<n;++i) e[i]=shape((i+.5)/n);
        for(int i=0;i<=n;++i) b[i]=shape(double(i)/n);
    }
    bool update(const std::vector<State>& u,double t,double dt,std::vector<State>& out) {
        double s=std::sin(3.141592653589793*t/.64);
        double g=s*s;
        for(int i=0;i<n;++i) p[i]=law(u[i].a).pressure+g*e[i];
        for(int i=0;i<n;++i) {
            double dp=0,dq=0;
            if(order==2 && i>0 && i+1<n) {
                dp=.5*slope(p[i]-p[i-1],p[i+1]-p[i]);
                dq=.5*slope(u[i].q-u[i-1].q,u[i+1].q-u[i].q);
            }
            // Both traces see the same exterior pressure at the common face.
            left[i]={invert(p[i]-dp-g*b[i],u[i].a),u[i].q-dq};
            right[i]={invert(p[i]+dp-g*b[i+1],u[i].a),u[i].q+dq};
            // Integrate the equilibrium pressure force inside the cell.
            double al=invert(p[i]-g*b[i],u[i].a);
            double ar=invert(p[i]-g*b[i+1],u[i].a);
            source[i]=law(ar).pi-law(al).pi;
        }
        State in=physical(left[0]);
        for(int i=0;i<n;++i) {
            State f=(i+1==n)?physical(right[i]):llf(right[i],left[i+1]);
            out[i]={u[i].a+dt*n*(in.a-f.a),u[i].q+dt*n*(in.q-f.q+source[i])};
            if(!(out[i].a>1e-10) || !std::isfinite(out[i].a+out[i].q)) return false;
            in=f;
        }
        return true;
    }
};
}
extern "C" int cuff_run(int n,int order,double cfl,int count,const double *samples,
                        double *output,double *stats,double amplitude) {
    Sleeve model(n,order);
    std::vector<State> u(n,{1.,.12}),y(n),z(n);
    for(double& v:model.e) v*=amplitude/48;
    for(double& v:model.b) v*=amplitude/48;
    double t=0,low=1;
    int steps=0,retries=0;
    for(int k=0;k<count;++k) {
        while(t<samples[k]) {
            double vmax=0;
            for(auto v:u) vmax=max(vmax,speed(v));
            double dt=min(samples[k]-t,cfl/(n*vmax));
            if(++steps>500000) return -2;
            while(true) {
                if(t+dt<=t) return -1;
                if(model.update(u,t,dt,y) && model.update(y,t+dt,dt,z)) break;
                dt*=.5;
                ++retries;
            }
            for(int i=0;i<n;++i) {
                u[i]={.5*(u[i].a+z[i].a),.5*(u[i].q+z[i].q)};
                low=min({low,u[i].a,y[i].a,z[i].a});
            }
            t+=dt;
        }
        for(int i=0;i<n;++i) {
            output[(k*2)*n+i]=u[i].a;
            output[(k*2+1)*n+i]=u[i].q;
        }
        stats[4*k]=t;
        stats[4*k+1]=low;
        stats[4*k+2]=steps;
        stats[4*k+3]=retries;
    }
    return 0;
}
