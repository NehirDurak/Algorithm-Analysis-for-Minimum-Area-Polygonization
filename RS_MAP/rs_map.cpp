// CS301 Q2.2. RS-MAP based on Taranilla, Gagliardi and Hernandez Penalver
// (CACIC 2011), sections 2 and 3.2. Q4 coordinates: [0,9999], general position.
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>
using namespace std;
using I = long long;
struct Point { I x,y; int id; };
using Poly = vector<Point>;
I cross(Point a, Point b, Point c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
I dist2(Point a, Point b) {
    return (a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y);
}
bool crosses(Point a, Point b, Point c, Point d) {
    return cross(a,b,c)*cross(a,b,d)<0 && cross(c,d,a)*cross(c,d,b)<0;
}
bool canInsert(const Poly& p, int j, Point q) {
    Point u=p[j], v=p[(j+1)%p.size()];
    for (int i=0; i<int(p.size()); ++i) {
        Point a=p[i], b=p[(i+1)%p.size()];
        if (a.id!=u.id && b.id!=u.id && crosses(u,q,a,b)) return false;
        if (a.id!=v.id && b.id!=v.id && crosses(q,v,a,b)) return false;
    }
    return true;
}
bool inside(Point a, Point b, Point c, Point r) {
    // CCW triangle. No other input point can lie on its boundary.
    return cross(a,b,r)>0 && cross(b,c,r)>0 && cross(c,a,r)>0;
}
Poly initial(Poly s, bool randomTriangle, mt19937& rng) {
    // RT: reject nonempty triangles. Bound retries to keep a polynomial budget.
    if (randomTriangle) {
        for (int trial=0; trial<int(s.size()); ++trial) {
            shuffle(s.begin(),s.end(),rng);
            if (cross(s[0],s[1],s[2])<0) swap(s[1],s[2]);
            int i=3;
            while (i<int(s.size()) && !inside(s[0],s[1],s[2],s[i])) ++i;
            if (i==int(s.size())) return {s[0],s[1],s[2]};
        }
    }
    // RGT: two nearest neighbours of a random anchor also give an empty triangle.
    shuffle(s.begin(),s.end(),rng);
    partial_sort(s.begin()+1,s.begin()+3,s.end(),[&](Point a,Point b){
        return dist2(s[0],a)<dist2(s[0],b);
    });
    if (cross(s[0],s[1],s[2])<0) swap(s[1],s[2]);
    return {s[0],s[1],s[2]};
}
Poly hull(Poly s) {
    sort(s.begin(),s.end(),[](Point a, Point b){
        return a.x==b.x ? a.y<b.y : a.x<b.x;
    });
    Poly h;
    for (int side=0; side<2; ++side) {
        int start=h.size();
        for (Point q:s) {
            while (int(h.size())>=start+2 && cross(h[h.size()-2],h.back(),q)<=0)
                h.pop_back();
            h.push_back(q);
        }
        h.pop_back();
        reverse(s.begin(),s.end());
    }
    return h;
}
bool keepsHullEmpty(const Poly& h, const Poly& remaining, Point q) {
    // The newly enclosed region is a fan over hull edges facing q.
    for (int i=0; i<int(h.size()); ++i) {
        Point a=h[i], b=h[(i+1)%h.size()];
        if (cross(a,b,q)>=0) continue;
        for (Point r:remaining)
            if (r.id!=q.id && inside(b,a,q,r)) return false;
    }
    return true;
}
double boundaryDistance2(const Poly& p, Point q) {
    double best=numeric_limits<double>::infinity();
    for (int i=0; i<int(p.size()); ++i) {
        Point a=p[i], b=p[(i+1)%p.size()];
        I dot=(q.x-a.x)*(b.x-a.x)+(q.y-a.y)*(b.y-a.y);
        I len=dist2(a,b);
        double c=cross(a,b,q);
        double d=dot<=0 ? dist2(a,q) : dot>=len ? dist2(b,q) : c*c/len;
        best=min(best,d);
    }
    return best;
}
Poly build(const Poly& s, int strategy, mt19937& rng) {
    Poly p=initial(s,strategy>=4,rng), rem;
    for (Point q:s)
        if (q.id!=p[0].id && q.id!=p[1].id && q.id!=p[2].id) rem.push_back(q);
    int mode=(strategy-1)%3; // GP, RP, GAr
    while (!rem.empty()) {
        Poly h=hull(p);
        if (mode==1) shuffle(rem.begin(),rem.end(),rng);
        double nearest=numeric_limits<double>::infinity();
        I cost=numeric_limits<I>::max();
        int edge=-1, chosen=-1;
        for (int k=0; k<int(rem.size()); ++k) {
            Point q=rem[k];
            if (!keepsHullEmpty(h,rem,q)) continue;
            double distance=mode==0 ? boundaryDistance2(p,q) : 0;
            if (mode==0 && distance>=nearest) continue;
            I limit=mode==2 ? cost : numeric_limits<I>::max();
            int pos=-1;
            for (int j=0; j<int(p.size()); ++j) {
                I c=cross(p[j],p[(j+1)%p.size()],q);
                if (c<0 && -c<limit && canInsert(p,j,q)) {
                    pos=j;
                    limit=-c;
                }
            }
            if (pos<0) continue;
            nearest=distance;
            chosen=k;
            edge=pos;
            cost=limit;
            if (mode==1) break;
        }
        if (chosen<0) return {};
        p.insert(p.begin()+edge+1,rem[chosen]);
        rem.erase(rem.begin()+chosen);
    }
    return p;
}
extern "C" int solve(int n, const int* xy, unsigned seed, int rounds, int* orders) {
    Poly s;
    for (int i=0;i<n;++i) s.push_back({xy[2*i],xy[2*i+1],i});
    mt19937 rng(seed);
    I best=numeric_limits<I>::max();
    int winner=-1;
    for (int r=0;r<6*rounds;++r) {
        Poly p=build(s,1+r%6,rng);
        if (p.empty()) return -1;
        I area=0;
        for (int i=0;i<n;++i) {
            orders[r*n+i]=p[i].id;
            Point a=p[i], b=p[(i+1)%n];
            area+=a.x*b.y-a.y*b.x;
        }
        if (area<best) { best=area; winner=r; }
    }
    return winner;
}
