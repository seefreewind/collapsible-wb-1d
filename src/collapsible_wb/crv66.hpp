// Phase 63 projection and physical entropy check. The eye has drag but
// no prescribed discrete steady reference. Drag remains in both candidates.
inline Traces sonic65(Pair L, Pair R, Material m, Material n){
 Data l=eval(L,{m.k,m.r,0.}),r=eval(R,{n.k,n.r,0.});
 const double deltaH=(r.h-l.h)+(n.e-m.e);
 bool left=m.e>n.e||(m.e==n.e&&(m.k>n.k||(m.k==n.k&&m.r>=n.r)));
 Material ref=left?m:n;
 ref.e=0.;
 Pair a=L,b=R;
 bool jump=m.e!=n.e||m.k!=n.k||m.r!=n.r,clip=false;
 if(jump){
   Pair &x=left?b:a;
   Data source=left?r:l;
   source.h+=left?n.e-m.e:m.e-n.e;
   bool sup=abs(source.u)>source.c;
   // Transfer strain to the common material as an initial guess only.
   // Preserve discharge, branch, residual test and bracketed fallback.
   if(!sup)x.a*=ref.r/(left?n.r:m.r);
   Data v=eval(x,ref);
   for(int j=0;j<10;j++){
     double gap=source.h-v.h;
     if(abs(gap)<2e-15*(1+abs(source.h)))break;
     double slope=v.c*v.c-v.u*v.u;
     if(abs(slope)<1.e-12)break;
     x.a*=exp(clamp(gap/slope,-.25,.25));
     v=eval(x,ref);
   }
   if((abs(v.u)>v.c)!=sup||abs(v.h-source.h)>2.e-13*(1+abs(source.h))){
     x.a=reconstruct(source.h,x.q,ref,sup,true);
     v=eval(x,ref);
   }
   clip=v.h-source.h>1.e-11*(1+abs(source.h));
 }
 Data u=eval(a,ref),v=eval(b,ref);
 Pair df{b.q-a.q,v.f-u.f},vis=max(u.s,v.s)*(b-a);
 Traces t{.5*(df-vis),.5*(df+vis),0};
 l.h=0.;r.h=deltaH;
 if(!jump||(!clip&&physicalProduction(L,l,r,t)>=0))return t;
 double z=sqrt(L.a*R.a/(.5*(l.c*l.c+r.c*r.c))),dh=r.h-l.h,dq=R.q-L.q;
 bool forward=l.u>l.c && r.u>r.c, reverse=l.u<-l.c && r.u<-r.c;
 if(forward||reverse){
   Data down=forward?r:l;
   double loss=.5*(z*dh*dh+dq*dq/z);
   Pair out{dq,down.u*dq+(forward?R.a:L.a)*dh+(loss-(forward?1.:-1.)*dq*dh)/down.u};
   return forward?Traces{{0,0},out,1}:Traces{out,{0,0},1};
 }
 double dl=.5*(dq-z*dh),dr=.5*(dq+z*dh);
 return {{dl,l.u*dl+.5*L.a*(dh-dq/z)},{dr,r.u*dr+.5*R.a*(dh+dq/z)},1};
}
extern "C" int face65(Pair* y,Material* m,Pair* f){
 auto t=sonic65(y[0],y[1],m[0],m[1]);
 f[0]=t.l;f[1]=t.r;return t.branch;
}
// Complete RK stage, shared coefficient across all three nodes.
inline double weight65(const double *a,const double *b,const double *s){
 double w=0;
 for(int i=0;i<3;i++)if(a[i]<s[i]){
   if(!(b[i]>s[i]))return -1;
   w=max(w,nextafter((s[i]-a[i])/(b[i]-a[i]),1.));
 }
 return w;
}

// 0: raw-area control, 1: normalized area, 2: normalized + Q,H departure.
inline bool sensor66(const Pair* y,const Node* g,const Data* d,int mode){
 double a[3];
 for(int i=0;i<3;i++){
   if(abs(d[i].u)>.85*d[i].c)return true;
   a[i]=mode?y[i].a/g[i].r:y[i].a;
 }
 double top=max({a[0],a[1],a[2]});
 if(top-min({a[0],a[1],a[2]})<=.17*top)return false;
 if(mode!=2)return true;
 double cmin=min({d[0].c,d[1].c,d[2].c});
 double ac=min({y[0].a*d[0].c,y[1].a*d[1].c,y[2].a*d[2].c});
 double dh=max({d[0].h,d[1].h,d[2].h})-min({d[0].h,d[1].h,d[2].h});
 double dq=max({y[0].q,y[1].q,y[2].q})-min({y[0].q,y[1].q,y[2].q});
 return dh>.17*cmin*cmin || dq>.17*ac;
}
extern "C" int flag66(Pair* y,Node* g,int mode){
 Data d[3];
 for(int i=0;i<3;i++)d[i]=eval(y[i],{g[i].k,g[i].r,g[i].w});
 return sensor66(y,g,d,mode);
}
