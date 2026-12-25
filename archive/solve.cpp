#include<bits/stdc++.h>
#include<omp.h>
using namespace std;
constexpr double pi=M_PI;
double sq(double x){return x*x;}

int main(int argc,char**argv){
 int id=atoi(argv[1]),t=atoi(argv[2]);bool test=argc>4;
 int n=test?8:8192;vector<string> rows(n);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<n;i++){
  mt19937_64 gen(((uint64_t)id<<32)+((uint64_t)t<<24)+i);
  uniform_real_distribution<double> uni; normal_distribution<double> norm;
  auto U=[&](){return uni(gen);};auto G=[&](){return norm(gen);};
  ostringstream s;s<<setprecision(11)<<'[';int col=0;
  auto put=[&](double a){if(col++)s<<',';s<<a;};

 double u=U(),v=U(),a=.25+.25*t,r=0,s1=0,M=0,H=0,th=.4+.13*v,sig=.04+.12*u;
 int N=test?1024:65536;auto tail=[](double z){return .5*erfc(z/sqrt(2.));};
 r=tail(th/sig);
 if(id==3182){double P=.003+.12*u;for(int j=0;j<N;j++){double x=14.*(j+.5)/N-7,k=exp(x),p=P*exp(-.5*sq(x/a));
 H+=p*p*14/N;M+=sq(4*k*k/9)*exp(-k*k)*p*14/N;}
 r=tail(th/(4*sqrt(P)/9));s1=tail(th/sqrt(M));}
 else if(id==2273){double beta=2+20*u,K=a,tc=log1p(th)/4,Y=K*expm1(beta*tc);
 r=exp(-K*beta*tc);s1=exp(-Y);H=tc;
 for(int j=0;j<N;j++){double y=40.*(j+.5)/N;M+=s1*exp(-y)*pow(max(0.,expm1(4*log1p((Y+y)/K)/beta)-th),.36)*40/N;}}
 else if(id==4944){for(int j=0;j<N;j++){double y=35.*(j+.5)/N,w=exp(-y)*35/N,T=th*(1+2*sq(.3*a)*y)+.08*(u-.5);H+=T*w;s1+=w*tail(T/sig);M+=w*tail(T/sig)*pow(sig*sig/T,.36);}}
 else {if(id==8645){double med=.06+.88*u;r=tail(-log(med)/a);}
 for(int j=0;j<N;j++){double x=24.*(j+.5)/N-12,w=exp(-.5*x*x)*24/N/sqrt(2*pi);
 if(id==8645){double R=exp(a*x),C=(.06+.88*u)*R;H+=w*R*R;if(C>1+.5*v)s1+=w,M+=w*R*R;}
 else{double d=sig*x-a*(sq(sig*x)-sig*sig);if(d>th)s1+=w;M+=w*pow(d,4);H+=w*pow(sig*x,4);}}}
 for(double x:{u,v,a,r,s1,M,H})put(x);
  rows[i]=s.str()+"]";
 }
 ofstream f(argv[3]);f<<R"({"pc":)"<<id<<R"(,"task":)"<<t<<R"(,"columns":["u","v","scale","reference","modified","weighted","diagnostic"],"rows":[)";
 for(int i=0;i<n;i++)f<<(i?",":"")<<rows[i];f<<"]}\n";
}
