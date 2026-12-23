// The original independent MUSCL spatial operator is reused verbatim.
// Coordinate scaling is dt/L. The physical clock is never rescaled.
#include "cuff_muscl.cpp"
static State reservoir(State u,int normal);
extern "C" int run61(int n,int order,double length,int profile,int bc,
    int count,double *samples,double *output,double *stats,
    int cap,int bins,double *history) {
    Sleeve m(n,order);
    auto field=[=](double x){
        x=(x-.5)*length+.5;
        if(profile==2) return abs(x-.5)<=.25?48.:0.;
        if(profile==1) x=2*(x-.5)+.5;
        return x>0 && x<1 ? shape(x):0.;
    };
    for(int i=0;i<n;++i)m.e[i]=field((i+.5)/n);
    for(int i=0;i<=n;++i)m.b[i]=field(double(i)/n);
    std::vector<State> u(n,{1,.12}),y(n),z(n);
    double t=0,low=1,drift=0,mach=0;
    long double il=0,ir=0;
    int steps=0,retry=0;
    auto ports=[&](State l,State r){
        return std::pair<State,State>{bc?reservoir(l,-1):l,bc?reservoir(r,1):r};
    };
    auto step=[&](auto& a,double time,double dt,auto& b,State& q,double& deviation){
        if(!m.update(a,time,dt/length,b))return false;
        State l=m.left.front(),r=m.right.back();
        auto [x,w]=ports(l,r);
        q={x.q,w.q};
        deviation=max(abs(x.q-.12),abs(w.q-.12));
        if(bc){
            b.front().a+=dt*n/length*(x.q-l.q);
            b.back().a-=dt*n/length*(w.q-r.q);
            b.front().q+=dt*n/length*(physical(x).q-physical(l).q);
            b.back().q-=dt*n/length*(physical(w).q-physical(r).q);
        }
        return b.front().a>1.e-10 && b.back().a>1.e-10;
    };
    auto save=[&](double *p,int k){
        double g=std::sin(3.141592653589793*t/.64);g*=g;
        auto [l,r]=ports({invert(law(u[0].a).pressure+g*m.e[0],u[0].a),u[0].q},
                         {invert(law(u.back().a).pressure+g*m.e.back(),u.back().a),u.back().q});
        double row[]={t,l.a,l.q,r.a,r.q,double(il),double(ir),low,double(retry),drift,mach};
        std::copy(row,row+11,p);
        for(int j=0;j<k;++j){
            double a=0,q=0;
            for(int i=j*(n/k);i<(j+1)*(n/k);++i){a+=u[i].a;q+=u[i].q;}
            p[11+j]=a/(n/k);p[11+k+j]=q/(n/k);
        }
    };
    if(cap)save(history,bins);
    for(int j=0;j<count;++j){
        while(t<samples[j]){
            double v=0;
            for(auto a:u)v=max(v,speed(a));
            double dt=min(samples[j]-t,.42*length/(n*v));
            State f,h;
            double d,e;
            while(true){
                if(!(dt+t>t))return -1;
                if(step(u,t,dt,y,f,d)&&step(y,t+dt,dt,z,h,e))break;
                dt*=.5;++retry;
            }
            il+=.5*dt*(f.a+h.a);ir+=.5*dt*(f.q+h.q);
            drift=max({drift,d,e});
            for(int i=0;i<n;++i){
                u[i]={.5*(u[i].a+z[i].a),.5*(u[i].q+z[i].q)};
                low=min({low,u[i].a,y[i].a,z[i].a});
                mach=max(mach,abs(u[i].q/u[i].a)/std::sqrt(law(u[i].a).c2));
            }
            t+=dt;++steps;
            if(steps>500000 || (cap && steps>=cap))return -2;
            if(cap)save(history+steps*(11+2*bins),bins);
        }
        for(int i=0;i<n;++i){
            output[2*j*n+i]=u[i].a;output[(2*j+1)*n+i]=u[i].q;
        }
        save(stats+11*j,0);
    }
    return steps;
}
// Composite Simpson primitive in log A with a fractional last panel.
static double wave(double z){return std::sqrt(law(std::exp(z)).c2);}
static double panel(double a,double b){
    return (b-a)*(wave(a)+4*wave(.5*(a+b))+wave(b))/6;
}
static double I(double a){
    constexpr int M=32768;
    struct Table{
        double v[2*M+1];
        Table(){
            v[M]=0;
            for(int s:{-1,1})for(int i=1;i<=M;++i)
                v[M+s*i]=v[M+s*(i-1)]+panel(s*(i-1)/8192.,s*i/8192.);
        }
    };
    static const Table table;
    double z=std::log(a);
    int j=int(std::clamp(z*8192.,-double(M),double(M)));
    double x=j/8192.,sum=table.v[M+j];
    while(abs(z-x)>.001){double y=x+std::copysign(.001,z-x);sum+=panel(x,y);x=y;}
    return sum+panel(x,z);
}
static State reservoir(State u,int normal){
    double v=normal*u.q/u.a;
    if(v>=sqrt(law(u.a).c2))return u; // both families leave
    constexpr double H=.0072;
    static const double critical=[](){
        double l=.1,r=1.;
        for(int i=0;i<55;++i){
            double x=(l+r)/2;
            if(law(x).pressure+.5*law(x).c2>.0072)r=x;else l=x;
        }
        return (l+r)/2;
    }();
    static const double g=I(critical),c=sqrt(law(critical).c2);
    double w=v+I(u.a);
    if(w<=g-c)return {critical,-normal*critical*c};
    bool choke=w>=g+c;
    double l=critical,r=choke?max(2.,u.a):1.01;
    for(int i=0;i<51;++i){
        double x=(l+r)/2,d=w-I(x);
        if(choke?sqrt(law(x).c2)>d:law(x).pressure+.5*d*d>H)r=x;
        else l=x;
    }
    double b=(l+r)/2;
    return {b,normal*b*(w-I(b))};
}
extern "C" void port61(double a,double q,int normal,double *out){
    State b=reservoir({a,q},normal);
    out[0]=b.a;out[1]=b.q;
}
