#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
using Bits=vector<uint8_t>;
using LLR=vector<float>;

// Each returned path names its incoming parent and carries partial sums.
// Split adjacent pairs so the leaf order is bit-reversed in the archive.
struct Path {double cost; int parent; Bits word;};
struct Branch {double cost; int parent; uint8_t bit;};
static inline float correction(float a) {
    return a>17 ? 0 : log1pf(expf(-a));
}
static vector<Path> visit(const LLR& x,int n,const vector<double>& costs,
                          const uint8_t* mask,const uint8_t* frozen,int limit) {
    int m=costs.size();
    vector<Path> out;
    if(n==1){
        Branch b[128];
        int count=0;
        for(int i=0;i<m;i++){
            double base=costs[i]+correction(abs(x[i]));
            for(uint8_t bit=0;bit<2;bit++)
                if(*mask || *frozen==bit)
                    b[count++]={base+max(0.f,bit?x[i]:-x[i]),i,bit};
        }
        if(count>limit){
            nth_element(b,b+limit,b+count,[](Branch a,Branch b){return a.cost<b.cost;});
            count=limit;
        }
        out.reserve(count);
        for(int i=0;i<count;i++) out.push_back({b[i].cost,b[i].parent,{b[i].bit}});
        return out;
    }
    int h=n/2;
    LLR child(m*h);
    for(int i=0;i<m*h;i++){
        float a=x[2*i],b=x[2*i+1];
        child[i]=copysignf(min(abs(a),abs(b)),a*b)+correction(abs(a+b))-correction(abs(a-b));
    }
    auto left=visit(child,h,costs,mask,frozen,limit);
    child.resize(left.size()*h);
    vector<double> scores;
    for(int i=0;i<(int)left.size();i++){
        auto p=x.data()+left[i].parent*n;
        scores.push_back(left[i].cost);
        for(int j=0;j<h;j++) child[i*h+j]=p[2*j+1]+(left[i].word[j]?-p[2*j]:p[2*j]);
    }
    auto right=visit(child,h,scores,mask+h,frozen+h,limit);
    out.reserve(right.size());
    for(auto& r:right){
        auto& l=left[r.parent];
        Bits z(n);
        for(int j=0;j<h;j++){
            z[2*j]=l.word[j]^r.word[j];
            z[2*j+1]=r.word[j];
        }
        out.push_back({r.cost,l.parent,std::move(z)});
    }
    return out;
}
extern "C" void search_plane(const float* x,const uint8_t* mask,const uint8_t* frozen,int limit,uint8_t* result){
    auto paths=visit(LLR(x,x+16384),16384,{0.},mask,frozen,limit);
    auto best=min_element(paths.begin(),paths.end(),[](auto& a,auto& b){return a.cost<b.cost;});
    copy(best->word.begin(),best->word.end(),result);
}
