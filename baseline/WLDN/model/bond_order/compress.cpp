// Exact common-subexpression elimination for candidate graphs within ONE reaction.
// Node keys include the self state and the sorted multiset of typed neighbor states.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>
#include <vector>
namespace py=pybind11;
using Vec=std::vector<int>;
using Edge=std::array<int,3>;
using Adj=std::vector<std::vector<std::pair<int,int>>>;
struct Hash {
    size_t operator()(const Vec& v) const {
        size_t h=0; for(auto k:v) h^=size_t(k)+0x9e3779b9+(h<<6)+(h>>2);
        return h;
    }
};
struct Layer {
    std::unordered_map<Vec,int,Hash> intern;
    Vec self,src,dst,type;
    int node(int center,const std::vector<std::pair<int,int>>& nei,const Vec& states) {
        Vec key;key.reserve(1+nei.size());key.push_back(center);
        for(auto [j,t]:nei)key.push_back(states[j]*512+t);
        std::sort(key.begin()+1,key.end());
        int id=self.size();auto p=intern.emplace(key,id);
        if(p.second){
            self.push_back(center);
            for(size_t i=1;i<key.size();i++){
                src.push_back(key[i]/512);dst.push_back(id);type.push_back(key[i]%512);
            }
        }
        return p.first->second;
    }
};
py::array_t<int> arr(const Vec& v){
    py::array_t<int> out(v.size()); std::copy(v.begin(),v.end(),out.mutable_data());return out;
}
py::tuple compress(const Vec& atom,const std::vector<Edge>& bonds,
                   const std::vector<std::vector<Edge>>& edits,const Vec& inverse,int classes){
    int n=atom.size();
    if(classes*4>=512)throw std::invalid_argument("bond type vocabulary too large");
    // Reactant edge flags are retained as in the original ranker.
    std::vector<int> types(n*n),ring(n*n);
    for(auto [i,j,t]:bonds){
        types[n*i+j]=t/4;types[n*j+i]=inverse.at(t/4);ring[n*i+j]=ring[n*j+i]=t%4;
    }
    std::array<Layer,4> layers; Vec ref,da,db,pg,pi,mult;
    std::map<std::pair<int,int>,int> diffs;
    for(int g=-1;g<(int)edits.size();++g){
        auto current=types;
        if(g>=0)for(auto [i,j,t]:edits[g]){current[n*i+j]=t;current[n*j+i]=inverse.at(t);}
        Adj adj(n);
        for(int i=0;i<n;++i)for(int j=0;j<n;++j){
            int t=current[i*n+j];if(t)adj[j].emplace_back(i,t*4+ring[i*n+j]);
        }
        Vec state=atom,next(n);
        for(int k=0;k<3;++k){
            for(int i=0;i<n;++i)next[i]=layers[k].node(state[i],adj[i],state);
            state.swap(next);
        }
        if(g<0){ref=state;continue;}
        for(int i=0;i<n;++i){
            auto p=diffs.emplace(std::make_pair(state[i],ref[i]),(int)da.size());
            if(p.second){da.push_back(state[i]);db.push_back(ref[i]);}
            next[i]=p.first->second;
        }
        state.swap(next);
        std::map<int,int> counts;
        for(int i=0;i<n;++i)counts[layers[3].node(state[i],adj[i],state)]++;
        for(auto [k,c]:counts){pg.push_back(g);pi.push_back(k);mult.push_back(c);}
    }
    py::list ops;
    for(auto& l:layers)ops.append(py::make_tuple(arr(l.self),arr(l.src),arr(l.dst),arr(l.type)));
    return py::make_tuple(ops,arr(da),arr(db),arr(pg),arr(pi),arr(mult));
}
PYBIND11_MODULE(wldn_compress,m){m.def("compress",&compress);}
