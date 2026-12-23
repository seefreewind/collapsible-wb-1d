#include <cstdio>
// p=2 LGL split volume operator. Units: 1 mm, 1 mmHg, reference CRV area.
// Roe-ES default. LLF comparison uses identical volume and port terms.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct Pair { double a,q; };
struct Node { double r,k,w,invh; };
struct Data { double p,u,h,f,s,c; };
#include "roe.hpp"
#include "crv66.hpp"
struct Stepper {
 vector<unsigned char> flag;
 vector<Pair> high;
 bool force=false; int mode=2;
 long active=0,limited=0,retries=0;

 int n, na;
 const Node* g;
 const double *c;
 vector<Data> d;
 double sonic=0,flow=0,critical=1,throatMach=0;
 double loss=0,boundary=0,nodeLoss=0; int choked=0;
 double speed=0, qin=0, qout=0, pin=0, pout=0, iop=0,icp=0,pa=0;
 Stepper(int N,int M,const Node* G,const double* C):n(N),na(M),g(G),c(C),d(N){flag.resize(N/3);high.resize(N);}
 // c: period,IOP,ICP,IOPac,ICPAC,lag,Pa,PaAC,Pv,R1,R2,C,gamma,CFL,CRA-c,CRA-r,WB
 void rhs(const Pair* y,Pair* f,double t) {
   const double theta=6.283185307179586*t/c[0], wave=sin(theta);
   pa=c[6]+c[7]*(wave+.18*sin(2*theta-.3));
   iop=c[1]+c[3]*wave; icp=c[2]+c[4]*sin(theta-c[5]);
   const double pc=y[n].a;
   speed=loss=boundary=nodeLoss=0;
   bool net=c[22],roe=c[19];
   auto mat=[&](int i){return Material{g[i].k,g[i].r,net?g[i].w:icp+(iop-icp)*g[i].w};};
   for(int i=0;i<n;i++){
     const double a=y[i].a, u=y[i].q/a, z=a/g[i].r, z2=z*z,z4=z2*z2;
     double m=g[i].k*z4*z4*z2,b=g[i].k/(z*sqrt(z));
     double p=m-b+mat(i).e,cs=sqrt(10*m+1.5*b);
     d[i]={p,u,p+.5*u*u,a*(u*u+10./11*m-3*b),abs(u)+cs,cs};
     speed=max(speed,(abs(u)+cs)*g[i].invh);
   }
   for(int j=0;j<n;j+=3){
     const double inv=g[j].invh;
     if(c[16]&&g[j].k==g[j+1].k&&g[j].k==g[j+2].k&&g[j].r==g[j+1].r&&g[j].r==g[j+2].r&&mat(j).e==mat(j+1).e&&mat(j).e==mat(j+2).e){
       auto ec=[&](int i,int h){return ecflux(y[i],y[h],d[i],d[h],mat(j));};
       Pair a=ec(j,j+1),b=ec(j,j+2),z=ec(j+1,j+2);
       Pair L{y[j].q,d[j].f},R{y[j+2].q,d[j+2].f};
       f[j]=(-2*inv)*(4*(a-L)-(b-L));
       f[j+1]=(-2*inv)*(z-a);
       f[j+2]=(-2*inv)*((b-R)-4*(z-R));
       for(int k=j;k<j+3;k++)f[k].q-=c[12]*d[k].u;
       continue;
     }
     for(int k=0;k<3;k++){
       int i=j+k;
       double l=k==0?-3:(k==1?-1:1),r=k==0?-1:(k==1?1:3);
       double dq=l*(y[j].q-y[j+1].q)+r*(y[j+2].q-y[j+1].q);
       double dh=l*(d[j].h-d[j+1].h)+r*(d[j+2].h-d[j+1].h);
       double adv=d[i].u*dq+y[i].a*dh;
       if(!c[16]){
         double dp=l*(d[j].p-d[j+1].p)+r*(d[j+2].p-d[j+1].p);
         adv=l*(d[j].u*y[j].q-d[j+1].u*y[j+1].q)+r*(d[j+2].u*y[j+2].q-d[j+1].u*y[j+1].q)+y[i].a*dp;
       }
       f[i]={-inv*dq,-inv*adv-c[12]*d[i].u};
     }
   }
   for(int j=0;j<n;j+=3){
     flag[j/3]=force || sensor66(y+j,g+j,d.data()+j,mode);
   }
   copy(f,f+n,high.begin());
   auto dot=[&](int i,Pair a){return (d[i].p-.5*d[i].u*d[i].u)*a.a+d[i].u*a.q;};
   auto apply=[&](int i,Pair l,Pair r){
     int j=i+1;
     f[i]=f[i]-6*g[i].invh*l;
     f[j]=f[j]-6*g[j].invh*r;
     nodeLoss+=dot(i,l)+dot(j,r)-(y[j].q*d[j].h-y[i].q*d[i].h);
   };
   auto impose=[&](int i,Pair a,double sign){
     Pair df=physical(a,mat(i))-physical(y[i],mat(i));
     boundary+=sign*(y[i].q*d[i].h+dot(i,df));
     f[i]=f[i]+(sign*6*g[i].invh)*df;
   };
   for(int i=2;i<n-1;i+=3){
     int j=i+1;
     if(c[17]>0 && i+1==int(c[18])){
       // Critical short throat with nonlinear outgoing compatibility on both sides.
       auto trace=[&](int h,double sign,double q){
         Curve C{y[h],mat(h),sign};double A=y[h].a;
         for(int k=0;k<25;k++){
           double u=C.u(A),res=A*u-q;
           if(abs(res)<2e-13)return Pair{A,q};
           A=max(.6*A,A-res/(u+sign*eval({A,0},mat(h)).c));
         }
         return Pair{NAN,NAN};
       };
       Material t=mat(i);t.r=c[17];
       double z=critical;
       Pair L{},R{};
       Data T{};
       for(int it=0;it<25;it++){
          double a=t.r*z;
          flow=a*eval({a,0},t).c;
          L=trace(i,-1,flow);
          Data left=eval(L,mat(i));
          T=eval({a,flow},t);
          double res=T.h-left.h;
          if(abs(res)<2e-12)break;
          double slope=(60*t.k*pow(z,10)+.375*t.k/(z*sqrt(z)))*(1+left.c/L.a*a/T.c);
          z*=clamp(1-res/slope,.5,1.4);
          if(it==24){f[i].a=NAN;return;}
       }
       critical=z;
       R=trace(j,1,flow);
       sonic=eval(R,mat(j)).h<=T.p;
       throatMach=1;
       if(!sonic){
         double cap=flow;
         for(int it=0;it<25;it++){
           L=trace(i,-1,flow);R=trace(j,1,flow);
           Data left=eval(L,mat(i)),right=eval(R,mat(j));
           for(int k=0;k<20;k++){
             T=eval({t.r*z,flow},t);
             if(abs(T.p-right.h)<1e-12)break;
             z*=clamp(1-(T.p-right.h)/(T.c*T.c),.5,1.4);
           }
           throatMach=T.u/T.c;
           double res=left.h-T.h;
           if(abs(res)<2e-12)break;
           double slope=left.c/L.a+right.c/R.a*(1-throatMach*throatMach)+T.u/(t.r*z);
           flow=clamp(flow+res/slope,0.,cap);
           if(it==24){f[i].a=NAN;return;}
         }
       }
       apply(i,physical(L,mat(i))-physical(y[i],mat(i)),physical(y[j],mat(j))-physical(R,mat(j)));
       continue;
     }
     if(j==c[20]||j==c[21]){
       Traces t=junction(y[i],y[j],mat(i),mat(j));
       if(t.branch==1)choked++;
       apply(i,physical(t.l,mat(i))-physical(y[i],mat(i)),physical(y[j],mat(j))-physical(t.r,mat(j)));
       continue;
     }
     // Physical two-port/throat closures above always take precedence.
     if(flag[i/3]||flag[j/3]){
       auto t=sonic65(y[i],y[j],mat(i),mat(j));
       f[i]=f[i]-6*g[i].invh*t.l;
       f[j]=f[j]-6*g[j].invh*t.r;
       loss+=physicalProduction(y[i],d[i],d[j],t);
       continue;
     }
     if(g[i].k!=g[j].k||g[i].r!=g[j].r||mat(i).e!=mat(j).e){
       const auto t=ghr(y[i],y[j],mat(i),mat(j)).fluctuations;
       apply(i,t.l,t.r);
       continue;
     }
     double s=max(d[i].s,d[j].s);
     double q=.5*(y[i].q+y[j].q-s*(y[j].a-y[i].a));
     double flux=.5*(d[i].f+d[j].f-s*(y[j].q-y[i].q));
     if(roe){
       Pair F=ecflux(y[i],y[j],d[i],d[j],mat(i),&loss);
       q=F.a;flux=F.q;
     }else{
       double psiL=d[i].u*(d[i].f-y[i].q*d[i].u),psiR=d[j].u*(d[j].f-y[j].q*d[j].u);
       loss+=psiR-psiL-dot(j,{q,flux})+dot(i,{q,flux});
     }
     f[i].a-=6*g[i].invh*(q-y[i].q); f[i].q-=6*g[i].invh*(flux-d[i].f);
     f[j].a+=6*g[j].invh*(q-y[j].q); f[j].q+=6*g[j].invh*(flux-d[j].f);
   }
   int e=n-1;
   Curve inlet{y[0],mat(0),1},outlet{y[e],mat(e),-1};
   Pair L=net?inlet.port(c[23],0,true):inlet.port(pc,c[10]);
   Pair R=net?outlet.port(pc,c[10]):outlet.port(c[8]+c[24]*(icp-c[2]),0);
   impose(0,L,1);impose(e,R,-1);
   qin=L.q;qout=R.q;
   pin=eval(L,mat(0)).p;pout=eval(R,mat(e)).p;
   if(net){f[n]={(qout-(pc-c[8])/c[9])/c[11],0};return;}
   double supply=(pa-pc)/c[9];
   if(na){
     // Acoustic CRA in (pressure, flow), 4 mm, left prescribed pressure.
     double z=c[14]/c[15],v=c[14],ih=na/12.;
     speed=max(speed,ih*v);
     const Pair *Y=y+n+1; Pair *F=f+n+1;
     for(int j=0;j<na;j+=3) for(int k=0;k<3;k++){
       double l=k==0?-3:(k==1?-1:1),r=k==0?-1:(k==1?1:3);
       F[j+k]={-v*z*ih*(l*(Y[j].q-Y[j+1].q)+r*(Y[j+2].q-Y[j+1].q)),
               -v/z*ih*(l*(Y[j].a-Y[j+1].a)+r*(Y[j+2].a-Y[j+1].a))};
     }
     double scale=6*v*ih;
     for(int j=2;j<na-1;j+=3){
       double dp=Y[j+1].a-Y[j].a,dq=z*(Y[j+1].q-Y[j].q);
       double l=.5*scale*(dp-dq),r=-.5*scale*(dp+dq);
       F[j].a+=l; F[j].q-=l/z; F[j+1].a+=r; F[j+1].q+=r/z;
     }
     double left=scale*(pa-Y[0].a);
     F[0].a+=left; F[0].q+=left/z;
     int h=na-1;
     supply=(Y[h].a+z*Y[h].q-pc)/(z+c[9]);
     double right=scale*z*(Y[h].q-supply);
     F[h].a+=right; F[h].q-=right/z;
   }
   f[n]={(supply-qin)/c[11],supply-qout};
 }
 bool blend(const Pair* y,Pair* f,const Pair* start,double dt,double w,bool record){
   auto mat=[&](int i){return Material{g[i].k,g[i].r,c[22]?g[i].w:icp+(iop-icp)*g[i].w};};
   for(int j=0;j<n;j+=3){
     double a[3],b[3],s[3];
     bool bad=false;
     for(int k=0;k<3;k++){
       int i=j+k;
       a[k]=start[i].a+w*(y[i].a-start[i].a+dt*f[i].a);
       s[k]=max(1.e-8*g[i].r,.15*y[i].a);
       bad|=a[k]<s[k];
     }
     if(!flag[j/3]&&!bad)continue;
     Pair delta[3];
     for(int k=0;k<3;k++)delta[k]=Pair{0,-c[12]*d[j+k].u}-high[j+k];
     double diss=0;
     for(int k=0;k<2;k++){
       int i=j+k;
       auto t=sonic65(y[i],y[i+1],mat(i),mat(i+1));
       delta[k]=delta[k]-(k?1.5:6.)*g[i].invh*t.l;
       delta[k+1]=delta[k+1]-(k?6.:1.5)*g[i].invh*t.r;
       diss+=physicalProduction(y[i],d[i],d[i+1],t);
     }
     for(int k=0;k<3;k++)b[k]=a[k]+w*dt*delta[k].a;
     double theta=flag[j/3]?1.:weight65(a,b,s);
     if(!(theta>=0&&theta<=1))return false;
     if(record){active++;limited+=!flag[j/3];}
     loss+=theta*diss;
     for(int k=0;k<3;k++){
       int i=j+k;
       f[i]=f[i]+theta*delta[k];
       if(!(start[i].a+w*(y[i].a-start[i].a+dt*f[i].a)>=s[k]))return false;
     }
   }
   return true;
 }
};
// Each Euler candidate must retain a margin above the native nodal floor.
static bool meanStepAllowed(const Pair* state,const Pair* rhs,int n,double dt,double floor){
 for(int i=0;i<n;i+=3){
   const double mean=(state[i].a+4*state[i+1].a+state[i+2].a)/6;
   const double rate=(rhs[i].a+4*rhs[i+1].a+rhs[i+2].a)/6;
   if(!isfinite(mean) || !isfinite(rate) || mean<floor ||
      (rate<0 && dt*(-rate)>.9*(mean-floor)))return false;
 }
 return true;
}

extern "C" int integrate66(int n,int na,const Node* g,const double* c,Pair* y,int count,
 int samples,double* out,double* stats){
 int size=n+na+1;
 Stepper op(n,na,g,c);op.mode=int(c[25]);
 vector<Pair> v(size),f(size);
 double t=0,lo=1e30,fast=0,minstep=1e30; long steps=0;
 for(int row=0;row<=count;row++){
   double target=c[0]*row/samples;
   while(t<target){
     const int originalChokes=op.choked;
     op.rhs(y,f.data(),t);
     double dt=min(target-t,c[13]/(5*op.speed));
     if(!(dt>0)||steps>100000000) return 1;
     minstep=min(minstep,c[13]/(5*op.speed));
     bool accepted=false;
     for(int attempt=0;attempt<32 && !accepted;attempt++){
       if(!(t+dt>t))return 1;
       long before=op.active,oldLimited=op.limited;
       if(attempt)op.rhs(y,f.data(),t);
       double trialMin=lo,trialMach=fast;
       accepted=true;
       for(int stage=0;stage<3 && accepted;stage++){
         if(stage)op.rhs(v.data(),f.data(),t+(stage==1?dt:.5*dt));
         const double w=stage==0?1:(stage==1?.25:2./3);
         const Pair *z=stage?v.data():y;
         if(!op.blend(z,f.data(),y,dt,w,true)||!meanStepAllowed(z,f.data(),n,dt,1.e-9)){
           accepted=false;
           break;
         }
         for(int i=0;i<size;i++){
           v[i]={y[i].a+w*(z[i].a-y[i].a+dt*f[i].a),
                 y[i].q+w*(z[i].q-y[i].q+dt*f[i].q)};
           if(!isfinite(v[i].a) || !isfinite(v[i].q) || (i<n && !(v[i].a>1.e-9))){
             accepted=false;
             break;
           }
           if(i<n){
             trialMin=min(trialMin,v[i].a/g[i].r);
             trialMach=max(trialMach,abs(op.d[i].u)/op.d[i].c);
           }
         }
       }
       if(accepted){
         lo=trialMin;
         fast=trialMach;
       }else{
         op.choked=originalChokes;op.active=before;op.limited=oldLimited;op.retries++;
         dt*=.5;
       }
     }
     if(!accepted)return 2;
     copy(v.begin(),v.end(),y);t+=dt;steps++;
   }
   op.rhs(y,f.data(),t);
   if(!op.blend(y,f.data(),y,0,1,false))return 3;
   double *r=out+row*(18+2*n);
   double rate=0,drag=0;
   for(int i=0;i<n;i++){
     double weight=(i%3==1?4.:1.)/(6*g[i].invh);
     rate+=weight*((op.d[i].p-.5*op.d[i].u*op.d[i].u)*f[i].a+op.d[i].u*f[i].q);
     drag+=weight*c[12]*op.d[i].u*op.d[i].u;
   }
   r[13+2*n]=rate;r[14+2*n]=op.boundary;r[15+2*n]=drag;r[16+2*n]=op.loss;r[17+2*n]=op.nodeLoss;
   r[0]=t;r[1]=op.pa;r[2]=op.iop;r[3]=op.icp;r[4]=y[n].a;r[5]=op.qin;r[6]=op.qout;
   r[7]=y[n].q;r[8]=op.pin;r[9]=op.pout;r[10+2*n]=op.flow;r[11+2*n]=op.throatMach;r[12+2*n]=op.sonic;
   for(int i=0;i<n;i++){r[10+i]=y[i].a;r[10+n+i]=y[i].q;}
 }
 stats[4]=op.active;stats[5]=op.limited;stats[6]=op.retries;
 stats[0]=steps;stats[1]=lo;stats[2]=fast;stats[3]=minstep;
 return 0;
}

// Generic p=2 two-port serial test driver, with prescribed stage data.
// Each row of forcing stores inlet Q followed by all nodal external pressures.
extern "C" int serial(int n,int steps,Node *g,double *c,Pair *y,const double *forcing,double dt){
 Stepper op(n,0,g,c);op.force=c[24]>0;
 vector<Pair> v(n+1),f(n+1);
 for(int s=0;s<3*steps;s++){
   const double *data=forcing+s*(n+1);
   c[23]=data[0];
   for(int i=0;i<n;i++)g[i].w=data[i+1];
   int j=s%3;
   const Pair *x=j?v.data():y;
   op.rhs(x,f.data(),0);
   if(!op.blend(x,f.data(),y,dt,j==0?1:(j==1?.25:2./3),true)||!meanStepAllowed(x,f.data(),n,dt,1.e-12))return -1;
   double w=j==0?1:(j==1?.25:2./3);
   for(int i=0;i<=n;i++){
     v[i]={y[i].a+w*(x[i].a-y[i].a+dt*f[i].a),y[i].q+w*(x[i].q-y[i].q+dt*f[i].q)};
     if(!isfinite(v[i].a)||!isfinite(v[i].q)||(i<n&&v[i].a<=0))return -1;
   }
   if(j==2)copy(v.begin(),v.end(),y);
 }
 return op.choked;
}
extern "C" void ghr_face(Pair* U,Material* m,Pair* out){
 const auto t=ghr(U[0],U[1],m[0],m[1]).fluctuations;
 out[0]=t.l;out[1]=t.r;
}
