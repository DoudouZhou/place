// C++17. Bipartite Ising posterior with fixed row and column sign counts.
// A_ij = (log f_+(x_ij)-log f_-(x_ij))/2 for finite cells; zero on hard edges.
// A hard edge is enforced in the component representation, never approximated.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include <numeric>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <exception>
using namespace std;
using Vec=vector<double>;
using Ind=vector<int>;
struct RNG {
    mt19937_64 r;
    RNG(uint64_t s):r(s){}
    double u(){return (r()>>11)*0x1p-53;}
    int pick(int k){return int(k*u());}
};
// Fixed-count distribution exp(sum_i sign_i h_i), sign_i in {-1,+1}.
// Subtract the k-th largest field and normalize each factor by exp(abs(h_i-shift)).
// A maximal weight term at count k is then exactly 1 and Z_scaled is in [1,2^m].
// m<=500 here. No clipping of the statistical model.
struct DP {
    int m,k,s;
    Vec tmp,a,b,d;
    double prep(const Vec &h,int plus) {
        m=int(h.size()); k=plus; s=k+1;
        if(k<0 || k>m) throw runtime_error("infeasible count");
        if(k==0 || k==m) return (k==0?-1.:1.)*accumulate(h.begin(),h.end(),0.);
        tmp=h; nth_element(tmp.begin(),tmp.begin()+k-1,tmp.end(),greater<double>());
        const double shift=tmp[k-1];
        double base=shift*(2*k-m);
        a.resize(m);b.resize(m);d.resize((m+1)*s);d[0]=1.;
        for(int i=0;i<m;i++){
            const double x=h[i]-shift;
            base+=abs(x);
            const double e=exp(-2.*abs(x));
            a[i]=x>=0?1.:e; b[i]=x>=0?e:1.;
            const double *prev=&d[i*s];
            double *cur=&d[(i+1)*s];
            const int lo=max(0,k-m+i+1),hi=min(k,i+1);
            if(!lo)cur[0]=prev[0]*b[i];
            // Obtain both boundaries separately and avoid stale memory.
            for(int j=max(lo,1);j<=min(i,hi);j++)cur[j]=prev[j]*b[i]+prev[j-1]*a[i];
            if(i+1<=k)cur[i+1]=prev[i]*a[i];
        }
        const double v=d[m*s+k]; if(!(v>=.999 && isfinite(v)))throw runtime_error("DP scale");
        return base+log(v);
    }
    void draw(RNG &r,const Ind &ix,Vec &z){
        int q=k;
        for(int i=m;i>0;i--){
            bool plus=(q==i)||(q>0 && r.u()*d[i*s+q] < a[i-1]*d[(i-1)*s+q-1]);
            z[ix[i-1]]=plus?1.:-1.; q-=int(plus);
        }
        if(q)throw runtime_error("count mismatch");
    }
};
struct Block{Ind rows,cols;};
struct Sampler {
    int n,p; Vec A,B; RNG gen; vector<Block> blocks; Ind fr,fc,lr,lc;
    Vec z,c; DP row,col,other;
    Sampler(int n_,int p_,const double *aa,const int *groups,const double *init,uint64_t seed):
        n(n_),p(p_),A(aa,aa+n*p),B(p*n),gen(seed),z(init,init+n),c(init+n,init+n+p){
        for(int i=0;i<n;i++)for(int j=0;j<p;j++) B[j*n+i]=A[i*p+j];
        blocks.resize(*max_element(groups,groups+n+p));
        for(int i=0;i<n;i++){int b=groups[i];if(b){blocks[b-1].rows.push_back(i);lr.push_back(i);}else fr.push_back(i);}
        for(int j=0;j<p;j++){int b=groups[n+j];if(b){blocks[b-1].cols.push_back(j);lc.push_back(j);}else fc.push_back(j);}
    }
    static int total(const Ind &ix, const Vec &x){int v=0;for(int i:ix)v+=int(x[i]);return v;}
    int freeplus(const Ind &ix,const Ind &fixed,const Vec &x){return (int(ix.size())-total(fixed,x))/2;}
    static void field(const Vec &a, const Vec &x, Vec &out,double beta){
        int w=int(x.size()),h=int(a.size())/w;out.resize(h);
        for(int i=0;i<h;i++){
            const double *v=&a[i*w];double s=0;
            for(int j=0;j<w;j++)s+=v[j]*x[j];
            out[i]=s*beta;
        }
    }
    static double logC(int n,int k){return lgamma(n+1.)-lgamma(k+1.)-lgamma(n-k+1.);}
    static double prep_block(DP &dp,const Vec &h,const Ind &freeIx,const Ind &fixed,const Vec &x){
        Vec hf;hf.reserve(freeIx.size());
        for(int i:freeIx) hf.push_back(h[i]);
        int k=(int(freeIx.size())-total(fixed,x))/2;
        double out=dp.prep(hf,k);
        for(int i:fixed)out+=h[i]*x[i];
        return out;
    }
    // Marginal MH move in the state of hard components and free column signs.
    // Reverse move chooses the same components, then the opposite compensators.
    // Free row signs are integrated out, then redrawn exactly before next transition.
    void move(Vec &h,double &w,double beta){
        int g=int(blocks.size()); if(!g)return;
        Ind chosen;
        double coin=gen.u();
        if(g==1 || coin<.78)chosen.push_back(gen.pick(g));
        else if(coin<.97){int a=gen.pick(g),b=gen.pick(g-1);chosen={a,b+(b>=a)};}
        else for(int r=0;r<g;r++)if(gen.u()<.5)chosen.push_back(r);
        if(chosen.empty())return;
        int dr=0,dc=0;
        for(int b:chosen){dr+=total(blocks[b].rows,z);dc+=total(blocks[b].cols,c);}
        int nr=freeplus(fr,lr,z)+dr;
        if(nr<0 || nr>int(fr.size()))return;
        Ind affected;
        for(int b:chosen)for(int j:blocks[b].cols)affected.push_back(j);
        double logH=0.;
        if(dc){
            const int dir=(dc>0?-1:1);
            Ind pool;for(int j:fc)if(c[j]==dir)pool.push_back(j);
            int k=abs(dc),s=int(pool.size());
            if(s<k)return;
            for(int j=0;j<k;j++){int u=j+gen.pick(s-j);swap(pool[j],pool[u]);affected.push_back(pool[j]);}
            logH=logC(s,k)-logC(int(fc.size())-s+k,k);
        }
        Vec next=h;
        for(int j:affected){
            double t=2.*beta*c[j];const double *b=&B[j*n];
            for(int i=0;i<n;i++)next[i]-=t*b[i];
        }
        for(int b:chosen)for(int i:blocks[b].rows)z[i]*=-1.;
        const double nw=prep_block(other,next,fr,lr,z);
        if(log(gen.u())<nw-w+logH){
            for(int j:affected)c[j]*=-1.;
            h.swap(next);w=nw;swap(row,other);
        }else for(int b:chosen)for(int i:blocks[b].rows)z[i]*=-1.;
    }
    void sweep(double beta,int attempts){
        Vec h;
        field(B,z,h,beta);prep_block(col,h,fc,lc,c);col.draw(gen,fc,c);
        field(A,c,h,beta);double w=prep_block(row,h,fr,lr,z);
        if(blocks.size())for(int j=0;j<attempts;j++)move(h,w,beta);
        row.draw(gen,fr,z);
    }
    double score()const{Vec h;field(A,c,h,1.);return inner_product(z.begin(),z.end(),h.begin(),0.);}
    void exchange(Sampler &rhs){z.swap(rhs.z);c.swap(rhs.c);}
};
extern "C" int sample(int n,int p,const double *a,const int *groups,const double *init,uint64_t seed,
                   int warm,int draws,int moves,int chains,const double* beta,int8_t *out,double *traces,int *swaps){
    try{
        vector<Sampler> S;
        for(int j=0;j<chains;j++) S.emplace_back(n,p,a,groups,init+j*(n+p),seed+0x9e3779b97f4a7c15ULL*j);
        Vec e(chains,0.);
        for(int it=0;it<warm+draws;it++){
            for(int j=0;j<chains;j++){
                S[j].sweep(beta[j],moves);
                if(chains>1)e[j]=S[j].score();
            }
            for(int j=it%2;j<chains-1;j+=2){
                if(log(S[0].gen.u())<(beta[j]-beta[j+1])*(e[j+1]-e[j])){
                    S[j].exchange(S[j+1]);swaps[j]++;
                }
            }
            if(it>=warm){
                int r=it-warm;
                for(int i=0;i<n;i++)out[r*n+i]=int8_t(S[0].z[i]);
                if(chains>1 || r%10==0)traces[r]=S[0].score();
            }
        }
    }catch(const exception &e){return -1;}
    return 0;
}
