#include <limits>
// Scalar algebra shared by the CRV and serial-network drivers.
struct Material {double k,r,e;};
inline Data eval(Pair x,Material m){
 double u=x.q/x.a,z=x.a/m.r,s=z*z,t=s*s,b=m.k/(z*sqrt(z)),a=m.k*t*t*s;
 double p=a-b+m.e,c=sqrt(10*a+1.5*b);
 return {p,u,p+.5*u*u,x.a*(u*u+10./11*a-3*b),abs(u)+c,c};
}
inline Pair physical(Pair a,Material m){return {a.q,eval(a,m).f};}
inline Pair operator-(Pair x,Pair y){return {x.a-y.a,x.q-y.q};}
inline Pair operator+(Pair x,Pair y){return {x.a+y.a,x.q+y.q};}
inline Pair operator*(double c,Pair x){return {c*x.a,c*x.q};}
// Exact factorizations of dPi/dA and dp/dA secants, including equal states.
inline Pair ecflux(Pair x,Pair y,Data a,Data b,Material m,double* loss=nullptr){
 const double A=x.a,B=y.a;
 double l=A/m.r,r=B/m.r;
 double l2=l*l,r2=r*r,l4=l2*l2,r4=r2*r2,l5=l4*l,r5=r4*r;
 double d10=(l5+r5)*(l4+l*r*(l2+l*r+r2)+r4);
 double u=sqrt(l),v=sqrt(r),t=u*v;
 double neg=1/(t*(u+v));
 double dp=d10+neg*(l+t+r)/(t*t);
 double dpi=(10./11)*(l*d10+r5*r5)+3*neg;
 double mass=.5*(a.u+b.u)*m.r*dpi/dp;
 Pair F{mass,.5*((a.u+b.u)*mass+(a.f-a.u*x.q)+(b.f-b.u*y.q))};
 if(loss){
   double U=(u*a.u+v*b.u)/(u+v),C=sqrt(m.k*dpi);
   double dv=b.p-a.p-.5*(b.u*b.u-a.u*a.u),du=b.u-a.u;
   for(double s:{-1.,1.}){
     double lam=U+s*C,delta=max(lam-a.u-s*a.c,b.u+s*b.c-lam);
     double speed=abs(lam)<delta?.5*(delta+lam*lam/delta):abs(lam);
     double z=dv+lam*du,w=speed*z*(A+B)/(8*C*C);
     F.a-=w;F.q-=lam*w; *loss+=w*z;
   }
 }
 return F;
}
template<class Fn> double bisect(Fn fn,double lo,double hi){
 double fl=fn(lo),fh=fn(hi);
 if(fl==0)return lo;
 if(fh==0)return hi;
 if(fl*fh>0)return NAN;
 for(int i=0;i<110;i++){
   double mid=.5*(lo+hi),v=fn(mid);
   if(v==0||mid==lo||mid==hi)return mid;
   if((v>0)==(fl>0))lo=mid;else hi=mid;
 }
 return .5*(lo+hi);
}
double sonicArea(double q,Material m){
 if(q==0)return 0;
 return exp(bisect([&](double x){double a=exp(x);return a*eval({a,0},m).c-abs(q);},log(m.r)-340,log(m.r)+16));
}
double reconstruct(double H,double q,Material m,bool sup,bool clip){
 double ac=sonicArea(q,m),low=m.r*exp(-64.);
 if(q && H<=eval({ac,q},m).h+1e-14)return clip?ac:NAN;
 return exp(bisect([&](double x){return eval({exp(x),q},m).h-H;},log(sup?low:max(ac,low)),sup?log(ac):log(m.r)+16));
}
struct Traces {Pair l,r;int branch;};
inline Traces reconstructedGhr(Pair L,Pair R,Material m,Material n,double& loss){
 bool lref=m.e>n.e||(m.e==n.e&&(m.k>n.k||(m.k==n.k&&m.r>=n.r)));
 Material ref=lref?m:n;
 auto project=[&](Pair x,Material M){
    M.e-=ref.e;
    Data a=eval(x,M);
    return Pair{reconstruct(a.h,x.q,{ref.k,ref.r,0.},abs(a.u)>a.c,true),x.q};
 };
 Pair a=lref?L:project(L,m),b=lref?project(R,n):R;
 if(!(a.a>0 && b.a>0)){
   loss=NAN;
   return {{NAN,NAN},{NAN,NAN},0};
 }
 ref.e=0.; // A common datum cancels before the entropy-variable difference.
 Pair F=ecflux(a,b,eval(a,ref),eval(b,ref),ref,&loss);
 return {F-physical(a,ref),physical(b,ref)-F,0};
}
struct MaterialFace {
 Traces fluctuations;
 double loss;
 double pathFraction;
};

inline double physicalProduction(Pair L,Data left,Data right,Traces trace){
 const double mass=L.q+trace.l.a;
 return (left.h-right.h)*mass
       + left.u*(trace.l.q-left.u*trace.l.a)
       + right.u*(trace.r.q-right.u*trace.r.a);
}

inline MaterialFace ghr(Pair L,Pair R,Material m,Material n){
 Data left=eval(L,{m.k,m.r,0.}),right=eval(R,{n.k,n.r,0.});
 const double dq=R.q-L.q,dh=(right.h-left.h)+(n.e-m.e);
 // physicalProduction uses only a head difference and the two velocities.
 left.h=0.; right.h=dh;
 const double scale=sqrt(L.a*R.a/(.5*(left.c*left.c+right.c*right.c)));
 const double pathLoss=.5*(scale*dh*dh+dq*dq/scale);
 const auto production=[&](Traces trace){return physicalProduction(L,left,right,trace);};

 // Use only the downstream fluctuation when both families travel together.
 const bool forward=left.u>left.c && right.u>right.c;
 const bool reverse=left.u<-left.c && right.u<-right.c;
 if(forward || reverse){
   const Data down=forward?right:left;
   const double area=forward?R.a:L.a;
   const double sign=forward?1.:-1.;
   const Pair outgoing{dq,down.u*dq+area*dh+(pathLoss-sign*dq*dh)/down.u};
   const Pair zero{0.,0.};
   const Traces trace=forward?Traces{zero,outgoing,0}:Traces{outgoing,zero,0};
   return {trace,production(trace),1.};
 }

 double projectedLoss=0.;
 const Traces raw=reconstructedGhr(L,R,m,n,projectedLoss);
 const double physical=production(raw);
 if(isfinite(physical) && physical>=0.)return {raw,physical,0.};

 const double massL=.5*(dq-scale*dh),massR=.5*(dq+scale*dh);
 const Traces fallback{
   {massL,left.u*massL+.5*L.a*(dh-dq/scale)},
   {massR,right.u*massR+.5*R.a*(dh+dq/scale)},0
 };
 if(!isfinite(physical))return {fallback,production(fallback),1.};
 const double margin=16*std::numeric_limits<double>::epsilon();
 const double weight=min(-physical/(pathLoss-physical)+margin,1.);
 const Traces blended{
   (1.-weight)*raw.l+weight*fallback.l,
   (1.-weight)*raw.r+weight*fallback.r,0
 };
 const double blendedLoss=production(blended);
 if(blendedLoss<0.)return {fallback,production(fallback),1.};
 return {blended,blendedLoss,weight};
}

struct Curve {
 Pair x; Material m; double sign;
 double u(double a)const{
   if(a==x.a)return x.q/x.a;
   double h=.5*log(a/x.a);
   // Midpoint quadrature in the roundoff limit.
   if(abs(h)<1e-6)return x.q/x.a+sign*2*h*eval({sqrt(x.a*a),0},m).c;
   static const double t[]={.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,.755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
   static const double w[]={.1894506104550685,.1826034150449236,.16915651939500254,.14959598881657673,.12462897125553387,.09515851168249278,.06225352393864789,.027152459411754095};
   double sum=0;
   for(int i=0;i<8;i++){
     double b=x.a*exp(h*(1+t[i]));
     sum+=w[i]*(eval({b,0},m).c+eval({a*x.a/b,0},m).c);
   }
   return x.q/x.a+sign*h*sum;
 }
 Pair port(double P,double resistance,bool prescribeQ=false)const{
    double a=x.a;
    if(sign<0&&x.q/a>=eval(x,m).c)return x;
    for(int it=0;it<30;it++){
      double v=u(a);Data d=eval({a,a*v},m);
      if(sign<0&&v>=d.c){
        a=bisect([&](double b){return u(b)-eval({b,0},m).c;},a,x.a);
        return {a,a*u(a)};
      }
      double res=prescribeQ?a*v-P:d.p+sign*resistance*a*v-P;
      if(abs(res)<1e-13 || (sign>0 && !prescribeQ && abs(res)<2e-14*resistance)){
        if(v<=-d.c||(sign>0&&v>=d.c))return {NAN,NAN};
        return {a,prescribeQ?P:a*v};
      }
      double slope=prescribeQ?v+sign*d.c:d.c*d.c/a+sign*resistance*(v+sign*d.c);
      a=max(.6*a,a-res/slope);
    }
    return {NAN,NAN};
 }
};
Traces junction(Pair L,Pair R,Material m,Material n,bool force=false){
 auto reverse=[&](){
   Traces t=junction({R.a,-R.q},{L.a,-L.q},n,m,true);
   return Traces{{t.r.a,-t.r.q},{t.l.a,-t.l.q},t.branch};
 };
 if(!force&&R.q/R.a<=-eval(R,n).c)return reverse();
 if(L.q/L.a>=eval(L,m).c){
   double b=sonicArea(L.q,n),gap=eval(L,m).h-eval({b,L.q},n).h;
   if(gap < -1e-12)return {{NAN,NAN},{NAN,NAN},-1};
   if(gap>1e-12)b=reconstruct(eval(L,m).h,L.q,n,true,false);
   return {L,{b,L.q},gap>1e-12?2:1};
 }
 Curve l{L,m,-1},r{R,n,1};
 for(int mode=force?1:0;mode<=1;mode++){
   double a=L.a,b=mode?.8*n.r:R.a;
   for(int it=0;it<35;it++){
     double u=l.u(a),v=mode?eval({b,0},n).c:r.u(b);
     Data A=eval({a,a*u},m),B=eval({b,b*v},n);
     double f=a*u-b*v,h=A.h-B.h;
     if(max(abs(f),abs(h))<5e-14){
       if(mode&&u<=A.c+1e-10)return {{a,b*v},{b,b*v},1};
       if(!mode && abs(u)<A.c && abs(v)<B.c)return {{a,a*u},{b,a*u},0};
       if(!mode && u<0)return reverse();
       break;
     }
     double z=b/n.r,z2=z*z,z4=z2*z2;
     double p=u-A.c,q=mode?-(60*n.k*z4*z4*z2+.375*n.k/(z*sqrt(z)))/v:-(v+B.c);
     double g=-A.c*p/a,k=B.c*q/b,det=p*k-q*g;
     if(abs(det)<1e-15)break;
     a+=clamp((q*h-k*f)/det,-.35*a,.35*a);
     b+=clamp((g*f-p*h)/det,-.35*b,.35*b);
   }
 }
 return {{NAN,NAN},{NAN,NAN},-1};
}
