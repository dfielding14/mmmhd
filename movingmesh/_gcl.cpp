// Approximate the minimum area-weighted velocity correction, then close the
// remaining volume defects exactly on the union of both Heun face graphs.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <vector>

namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Values = std::vector<double>;

struct Stage {
    Array<int> i, j;
    Array<bool> inside;
    Array<double> area, volume, speed;

    Stage(py::object m, const double *w, const bool *active, int n, bool open)
        : i(m.attr("i")), j(m.attr("j")), inside(m.attr("inside")), area(m.attr("area")),
          volume(m.attr("volume")), speed(i.size()) {
        Array<double> normal(m.attr("bisector")), offset(m.attr("offset")),
                      distance(m.attr("distance")), mid(m.attr("mid")), length(m.attr("length"));
        const int nf = i.size();
        if (j.size()!=nf || area.size()!=nf || volume.size()!=n || normal.size()!=2*nf ||
            offset.size()!=2*nf || mid.size()!=2*nf || distance.size()!=nf ||
            length.size()!=nf || inside.size()!=nf)
            throw py::value_error("Inconsistent cylindrical face arrays");
        const double factor = m.attr("factor").cast<double>();
        // Same instantaneous physical normal velocity as cylmesh.Mesh.speed.
        for (int f=0; f<nf; ++f) {
            const int u=i.data()[f], v=j.data()[f];
            if (u<0 || u>=n || v<0 || v>=n) throw py::value_error("Invalid cell index");
            speed.mutable_data()[f] = 0.;
            bool use=open ? active[u] || active[v] : active[u] && active[v];
            if (!inside.data()[f] || !use || !(area.data()[f]>0.)) continue;
            const double *a=w+2*u, *b=w+2*v, *d=normal.data()+2*f, *x=offset.data()+2*f;
            double s = .5*((a[0]+b[0])*d[0]+(a[1]+b[1])*d[1]);
            s += ((a[0]-b[0])*x[0]+(a[1]-b[1])*x[1])/distance.data()[f];
            speed.mutable_data()[f] = factor*mid.data()[2*f]*length.data()[f]*s/area.data()[f];
        }
    }
};

struct Edge { int j; double area; };

struct Graph {
    std::vector<int> row;
    std::vector<Edge> edges;
    explicit Graph(int n) : row(n+1) {}

    // Store each pair once per direction. A newly formed or vanishing face
    // shares its velocity correction with the other stage if it exists.
    void build(const Stage &a, const Stage &b, const bool *active, Values &rhs, double half_dt,
               int exterior) {
        auto visit = [&](auto op) {
            for (auto s : {&a, &b}) {
                for (int f=0; f<s->i.size(); ++f) {
                    int i=s->i.data()[f], j=s->j.data()[f];
                    double area=s->area.data()[f];
                    if (!active[i]) i=exterior;
                    if (!active[j]) j=exterior;
                    if (i!=j && i>=0 && j>=0 && s->inside.data()[f] && area>0.)
                        op(i, j, area, s->speed.data()[f]);
                }
            }
        };
        visit([&](int i, int j, double, double) { ++row[i]; ++row[j]; });
        std::partial_sum(row.begin(),row.end(),row.begin());
        edges.resize(row.back());
        visit([&](int i, int j, double area, double speed) {
            edges[--row[i]] = {j,area};
            edges[--row[j]] = {i,area};
            double swept = half_dt*area*speed;
            rhs[i] -= swept;
            rhs[j] += swept;
        });
        // A slot before the start of this row belongs to an earlier cell.
        std::vector<int> slot(rhs.size(),-1);
        int end=0;
        for (int i=0; i<int(rhs.size()); ++i) {
            int start=row[i];
            row[i]=end;
            for (int p=start; p<row[i+1]; ++p) {
                Edge e=edges[p];
                int &q=slot[e.j];
                if (q<row[i]) {
                    q=end;
                    edges[end++]=e;
                } else edges[q].area+=e.area;
            }
        }
        row.back()=end;
    }

    // Grow each component from a large cell. The reverse order gives small
    // cells the first chance to discharge their residual, favoring large faces.
    bool ordering(const double *vol, Values &rhs, std::vector<int> &order) const {
        const int n=rhs.size();
        std::vector<int> seen(n), component;
        Values capacity(n), linked(n);
        std::priority_queue<std::pair<double,int>> ready;
        for (int seed=0; seed<n; ++seed) {
            if (seen[seed]) continue;
            if (row[seed]==row[seed+1]) {
                if (std::abs(rhs[seed])>5.e-14*vol[seed]) return false;
                continue;
            }
            int root=seed;
            double error=0., sum=0.;
            component.clear();
            component.push_back(seed);
            seen[seed]=1;
            for (size_t k=0; k<component.size(); ++k) {
                int i=component[k];
                error+=rhs[i];
                sum+=vol[i];
                if (vol[i]>vol[root]) root=i;
                for (int p=row[i]; p<row[i+1]; ++p) {
                    auto [j,area]=edges[p];
                    capacity[i]+=area;
                    if (!seen[j]) {
                        component.push_back(j);
                        seen[j]=1;
                    }
                }
            }
            if (std::abs(error)>5.e-14*sum) return false;
            for (int i : component) rhs[i]-=(error/sum)*vol[i];
            ready.emplace(vol[root],root);
            seen[root]=2;
            size_t start=order.size();
            while (!ready.empty()) {
                int i=ready.top().second;
                ready.pop();
                order.push_back(i);
                for (int p=row[i]; p<row[i+1]; ++p) {
                    auto [j,area]=edges[p];
                    if (seen[j]==2) continue;
                    linked[j]+=area;
                    if (linked[j]>=.1*capacity[j]) {
                        ready.emplace(vol[j],j);
                        seen[j]=2;
                    }
                }
            }
            if (order.size()-start!=component.size()) return false;
        }
        std::reverse(order.begin(),order.end());
        return true;
    }
};

// Symmetric Gauss-Seidel preconditioned CG. For L = D - E - E^T and
// P = D - E (lower triangular), P^-1 L P^-T = P^-1 + P^-T - P^-1 D P^-T.
// Thus two triangular sweeps suffice for each iteration (Eisenstat's trick).
static bool project(const Graph &g, const Values &rhs, const Values &diag,
                    Values &phi, Values &lift) {
    int n=rhs.size();
    Values inv(n), residual(rhs), dir(n), stage(n), work(n);
    double rr=0.;
    for (int i=0; i<n; ++i) {
        inv[i]=1./diag[i];
        dir[i]=residual[i];
        residual[i]*=inv[i];
        rr+=dir[i]*residual[i];
        for (int p=g.row[i]; p<g.row[i+1]; ++p) {
            auto [j,area]=g.edges[p];
            residual[j]+=area*residual[i];
        }
    }
    for (int iter=1; iter<=80; ++iter) {
        if (rr>0.) {
            for (int i=n-1; i>=0; --i) {
                double value=dir[i];
                for (int p=g.row[i]; p<g.row[i+1]; ++p) {
                    auto [j,area]=g.edges[p];
                    value+=area*stage[j];
                }
                stage[i]=value*inv[i];
            }
            work=dir;
            double denom=0.;
            for (int i=0; i<n; ++i) {
                work[i]*=inv[i];
                denom+=dir[i]*work[i];
                double v=work[i]-stage[i];
                for (int p=g.row[i]; p<g.row[i+1]; ++p) {
                    auto [j,area]=g.edges[p];
                    work[j]+=area*v;
                }
            }
            if (!(denom>0.)) return false;
            double alpha=rr/denom, next=0.;
            for (int i=0; i<n; ++i) {
                phi[i]+=alpha*stage[i];
                residual[i]-=alpha*work[i];
                next+=diag[i]*residual[i]*residual[i];
            }
            for (int i=0; i<n; ++i)
                dir[i]=diag[i]*residual[i]+(next/rr)*dir[i];
            rr=next;
        }
        if (iter%8 && rr>0.) continue;
        // Compute the actual remaining volume defect. Spread it over ALL
        // available later neighbors in proportion to their shared areas.
        work=rhs;
        double energy=0., extra=0., peak=0., change=0.;
        bool accurate=true;
        for (int i=0; i<n; ++i) {
            double outgoing=0.;
            for (int p=g.row[i]; p<g.row[i+1]; ++p) {
                auto [j,area]=g.edges[p];
                double c=phi[i]-phi[j];
                work[i]-=area*c;
                work[j]+=area*c;
                outgoing+=area;
                energy+=area*c*c;
                peak=std::max(peak,std::abs(c));
            }
            lift[i]=outgoing>0. ? work[i]/outgoing : 0.;
            extra+=outgoing*lift[i]*lift[i];
            change=std::max(change,std::abs(lift[i]));
            for (int p=g.row[i]; p<g.row[i+1]; ++p) {
                auto [j,area]=g.edges[p];
                work[j]+=area*lift[i];
            }
            // Each root terminates one independent connected component.
            // Any feasible correction differs from the optimum by a circulation.
            // The gradient is orthogonal to it, so the lift alone bounds this
            // difference. Keep it below 1% in area norm and limit its peak too.
            if (outgoing==0.) {
                accurate &= extra<=8.1e-5*energy && change<=.009*peak;
                energy=extra=peak=change=0.;
            }
        }
        if (accurate) return true;
        if (!(rr>0.)) break;
    }
    return false;
}

static py::object face_speeds(py::object old, py::object next, Array<double> velocity,
                              double dt, Array<bool> mask, bool open, py::object swept) {
    int n=mask.size();
    const bool *active=mask.data();
    if (velocity.size()!=2*n) throw py::value_error("Expected two velocities per cell");
    Array<double> known;
    if (!swept.is_none()) {
        known=swept.cast<Array<double>>();
        if (known.size()!=n) throw py::value_error("Expected one cut volume per cell");
    }
    const double *cut=swept.is_none() ? nullptr : known.data();
    Stage a(old,velocity.data(),active,n,open), b(next,velocity.data(),active,n,open);
    Values defect(n);
    // Contract the inactive side to one exterior vertex. Its free datum
    // makes this a Dirichlet solve on just the fine cells, including cut edges.
    int exterior=-1;
    double total=0.;
    for (int i=0; i<n; ++i) {
        if (active[i]) {
            defect[i]=b.volume.data()[i]-a.volume.data()[i]-(cut ? cut[i] : 0.);
            total+=defect[i];
        } else if (open) exterior=i;
    }
    if (exterior>=0) defect[exterior]=-total;
    Graph graph(n);
    graph.build(a,b,active,defect,.5*dt,exterior);
    std::vector<int> order, rank(n,-1);
    if (!graph.ordering(b.volume.data(),defect,order)) return py::none();

    // Upper triangle of the reordered graph. All positive-area links point
    // toward later nodes and every non-root has at least one outgoing link.
    int m=order.size();
    Graph upper(m);
    Values rhs(m), diag(m), phi(m), lift(m);
    upper.edges.reserve(graph.row.back()/2);
    for (int i=0; i<m; ++i) rank[order[i]]=i;
    for (int k=0; k<m; ++k) {
        int i=order[k];
        rhs[k]=defect[i];
        for (int p=graph.row[i]; p<graph.row[i+1]; ++p) {
            auto [j,area]=graph.edges[p];
            diag[k]+=area;
            if (rank[j]>k) upper.edges.push_back({rank[j],area});
        }
        upper.row[k+1]=upper.edges.size();
    }
    if (!project(upper,rhs,diag,phi,lift)) return py::none();

    for (int i=0; i<n; ++i)
        defect[i]=b.volume.data()[i]-a.volume.data()[i]-(cut ? cut[i] : 0.);
    for (auto s : {&a,&b}) {
        for (int f=0; f<s->i.size(); ++f) {
            int i=s->i.data()[f], j=s->j.data()[f];
            if (!active[i]) i=exterior;
            if (!active[j]) j=exterior;
            if (i==j || i<0 || j<0 || !s->inside.data()[f] ||
                !(s->area.data()[f]>0.)) continue;
            int u=rank[i], v=rank[j];
            double correction=phi[u]-phi[v]+(u<v ? lift[u] : -lift[v]);
            s->speed.mutable_data()[f]+=(2./dt)*correction;
            double swept=.5*dt*s->area.data()[f]*s->speed.data()[f];
            defect[i]-=swept;
            defect[j]+=swept;
        }
    }
    for (int i=0; i<n; ++i)
        if (active[i] && !(std::abs(defect[i])<=1.e-13*b.volume.data()[i])) return py::none();
    return py::make_tuple(a.speed,b.speed);
}

PYBIND11_MODULE(_gcl,m) {
    m.def("face_speeds",&face_speeds,py::arg("old"),py::arg("new"),py::arg("velocity"),
          py::arg("dt"),py::arg("active"),py::arg("open_cut")=false,py::arg("cut_volume")=py::none());
}
