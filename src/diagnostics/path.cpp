// LASSO path for a supplied Gram matrix, without centering or column scaling.
// Solve for d = G_AA^{-1} sign(c_A), so on each step |c_A| decreases with slope 1.
// Advance to the next entry or zero crossing. Save the first knot of each requested size.
#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;
extern "C" int path(int p, const double* G, const double* h, double ridge,
                    int lo, int hi, double* low, double* high){
    vector<double> b(p),corr(h,h+p),v(p),d(hi),L(hi*hi);
    vector<int> in(p),signs,A;
    bool have=false;
    int next=0;
    for(int j=1;j<p;j++) if(abs(h[j])>abs(h[next])) next=j;
    double C=abs(h[next]);
    for(int iter=0;iter<8*p;iter++){
        if(next>=0){in[next]=1;A.push_back(next);signs.push_back(corr[next]>0?1:-1);}
        int k=A.size();
        if(!k||k>hi) return -1;
        for(int i=0;i<k;i++){
            for(int j=0;j<=i;j++){
                double t=G[A[i]*p+A[j]]+(i==j?ridge:0.);
                for(int m=0;m<j;m++)t-=L[i*hi+m]*L[j*hi+m];
                if(i==j && t<=0)return -2;
                L[i*hi+j]=i==j?sqrt(t):t/L[j*hi+j];
            }
            double q=signs[i];
            for(int j=0;j<i;j++)q-=L[i*hi+j]*d[j];
            d[i]=q/L[i*hi+i];
        }
        for(int i=k-1;i>=0;i--){
            for(int j=i+1;j<k;j++)d[i]-=L[j*hi+i]*d[j];
            d[i]/=L[i*hi+i];
        }
        fill(v.begin(),v.end(),0.);
        for(int i=0;i<k;i++){
            const double* col=G+A[i]*p;
            for(int j=0;j<p;j++)v[j]+=col[j]*d[i];
            v[A[i]]+=ridge*d[i];
        }
        double t=C;
        next=-1;
        for(int j=0;j<p;j++)if(!in[j]){
            double a=(C-corr[j])/(1.-v[j]),z=(C+corr[j])/(1.+v[j]);
            if(a>1e-15 && a<t){t=a;next=j;}
            if(z>1e-15 && z<t){t=z;next=j;}
        }
        int drop=-1;
        for(int i=0;i<k;i++){
            double z=-b[A[i]]/d[i];
            if(z>0 && z<t){drop=i;t=z;next=-1;}
        }
        for(int i=0;i<k;i++)b[A[i]]+=t*d[i];
        for(int j=0;j<p;j++)corr[j]-=t*v[j];
        C-=t;
        for(int i=0;i<k;i++)corr[A[i]]=C*signs[i];
        if(drop>=0){
            b[A[drop]]=0;in[A[drop]]=0;
            A.erase(A.begin()+drop);signs.erase(signs.begin()+drop);
        }
        if(!have && (int)A.size()==lo){copy(b.begin(),b.end(),low);have=true;}
        if((int)A.size()==hi && have){copy(b.begin(),b.end(),high);return iter+1;}
        if(next<0 && drop<0) return -3;
    }
    return -4;
}
