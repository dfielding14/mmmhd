// Incremental Voronoi geometry in the meridional half-plane. All bisectors
// use coordinates relative to the generator, even for a very small inner disk.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace py = pybind11;
using Index = std::int64_t;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tau = 6.28318530717958647693;
enum FaceKind { INTERIOR = 0, INNER = 1, SPHERE = 5 };  // movingmesh.cylmesh

struct Point {
    double r, z;
    Point operator+(Point b) const { return {r+b.r, z+b.z}; }
    Point operator-(Point b) const { return {r-b.r, z-b.z}; }
    Point operator*(double b) const { return {r*b, z*b}; }
};
static_assert(sizeof(Point) == 2*sizeof(double));
inline double dot(Point a, Point b) { return a.r*b.r + a.z*b.z; }
inline double cross(Point a, Point b) { return a.r*b.z - a.z*b.r; }
inline double norm2(Point a) { return dot(a, a); }
inline Point clockwise(Point a) { return {a.z, -a.r}; }

// The half-plane d.x <= b has a site id or, for a wall, -(side+1).
struct Plane { Point d; double b; int id; };
struct Corner { Plane incoming; Point x; };
struct HalfEdge { Point start; int id; };

Point intersection(Plane a, Plane b) {
    double det = cross(a.d, b.d);
    if (det == 0) throw std::runtime_error("Parallel bounding lines");
    return clockwise(b.d*a.b - a.d*b.b) * (1/det);
}

struct Domain {
    const Point *arc;
    int sides;
    double radius, inner2;
    std::vector<Point> normals;

    Domain(const Point *a, int n) : arc(a), sides(n), radius(a[n].z), inner2(radius*radius) {
        for (int i = 0; i < n; ++i) {
            Point d = clockwise(arc[i+1]-arc[i]);
            normals.push_back(d * (1/std::sqrt(norm2(d))));
            double b = dot(normals.back(), arc[i]);
            inner2 = std::min(inner2, b*b);
        }
        normals.push_back({-1, 0});  // R=0
        inner2 *= 1-32*eps;
    }

    Plane wall(Point p, int side) const {
        Point d = normals[side];
        double b = dot(d, arc[side]-p);
        if (!(b > 0)) throw std::invalid_argument("A generator lies outside the spherical boundary");
        return {d, b, -side-1};
    }
};

// Refit the spatial search to the new sites. An old neighbor list is a seed,
// never a restriction on which sites may cut the cell.
struct Tree {
    struct Node {
        Point lo, hi;
        int begin, end, left = -1, right = -1;
    };
    const Point *sites;
    std::vector<int> order;
    std::vector<Node> nodes;

    Tree(const Point *x, int n, const Array<int> &prior) : sites(x), order(n) {
        if (prior.size() == 0) {
            std::iota(order.begin(), order.end(), 0);
        } else {
            if (prior.size() != n) throw std::invalid_argument("Invalid site order");
            std::vector<bool> seen(n);
            for (int k = 0; k < n; ++k) {
                int j = order[k] = prior.data()[k];
                if (j < 0 || j >= n || seen[j]) throw std::invalid_argument("Invalid site order");
                seen[j] = true;
            }
        }
        nodes.reserve(n);
        build(0, n, prior.size() > 0);
    }

    int build(int begin, int end, bool refit) {
        int idx = nodes.size();
        nodes.push_back({{}, {}, begin, end});
        Point lo = sites[order[begin]], hi = lo;
        if (!refit || end-begin <= 8) {
            for (int k = begin+1; k < end; ++k) {
                Point p = sites[order[k]];
                lo = {std::min(lo.r,p.r), std::min(lo.z,p.z)};
                hi = {std::max(hi.r,p.r), std::max(hi.z,p.z)};
            }
        }
        if (end-begin > 8) {
            int mid = (begin+end)/2;
            if (!refit) {
                bool radial = hi.r-lo.r > hi.z-lo.z;
                std::nth_element(order.begin()+begin, order.begin()+mid, order.begin()+end,
                    [&](int i, int j) { return radial ? sites[i].r < sites[j].r : sites[i].z < sites[j].z; });
            }
            int left = nodes[idx].left = build(begin, mid, refit);
            int right = nodes[idx].right = build(mid, end, refit);
            if (refit) {
                const Node &a = nodes[left], &b = nodes[right];
                lo = {std::min(a.lo.r,b.lo.r), std::min(a.lo.z,b.lo.z)};
                hi = {std::max(a.hi.r,b.hi.r), std::max(a.hi.z,b.hi.z)};
            }
        }
        nodes[idx].lo = lo;
        nodes[idx].hi = hi;
        return idx;
    }

    static double distance2(Point p, const Node &b) {
        double r = std::max({b.lo.r-p.r, p.r-b.hi.r, 0.});
        double z = std::max({b.lo.z-p.z, p.z-b.hi.z, 0.});
        return r*r+z*z;
    }
};

struct Cell {
    const Domain &domain;
    const Tree &tree;
    std::vector<Corner> polygon, buffer;
    std::vector<int> seen, wall_seen;
    Point origin;
    int owner;
    double extent2;
    bool reused;

    Cell(const Domain &d, const Tree &t) :
        domain(d), tree(t), seen(t.order.size(), -1), wall_seen(d.sides+1, -1) {}

    Plane bisector(int j) const {
        Point d = tree.sites[j]-origin;
        double b = .5*norm2(d);
        if (!(b > 0)) throw std::invalid_argument("Coincident spherical generators");
        return {d, b, j};
    }

    // Intersect successive old supporting lines at the *new* generator
    // positions. A single turn and positive lengths certify a convex polygon.
    bool predict(int old, const Index *offset, const Index *neighbor,
                 const std::vector<int> &replacement) {
        if (old < 0) return false;
        polygon.clear();
        for (int k = offset[old]; k < offset[old+1]; ++k) {
            int j = neighbor[k];
            if (j >= 0) {
                j = replacement[j];
                if (j < 0) return false;
            }
            polygon.push_back({j < 0 ? domain.wall(origin, -j-1) : bisector(j), {}});
        }
        int turns = 0;
        Plane prev = polygon.back().incoming;
        for (Corner &v : polygon) {
            Plane next = v.incoming;
            if (cross(prev.d, next.d) <= 0) return false;
            turns += prev.d.z < 0 && next.d.z >= 0;
            v.x = intersection(prev, next);
            prev = next;
        }
        if (turns != 1) return false;
        // v.x is now at the beginning of its edge. Shift to the ending
        // vertex so the clipping pass can retain the incoming edge label.
        Point last = polygon.front().x;
        for (auto it = polygon.rbegin(); it != polygon.rend(); ++it) {
            if (!(cross(it->incoming.d, last-it->x) > 0)) return false;
            std::swap(last, it->x);
        }
        for (const Corner &v : polygon) {
            int j = v.incoming.id;
            if (j >= 0) seen[j] = owner;
            else wall_seen[-j-1] = owner;
        }
        return true;
    }

    void rectangle() {
        // An artificial side tangent to an arc vertex can leave a roundoff
        // sliver on the surface of a distant, highly elongated ghost cell.
        double r = 2*domain.radius;
        int axis = -domain.sides-1, box = axis-1;
        polygon = {
            {{{-1,0}, origin.r, axis}, Point{0,-r}-origin},
            {{{0,-1}, r+origin.z, box}, Point{r,-r}-origin},
            {{{1,0}, r-origin.r, box}, Point{r,r}-origin},
            {{{0,1}, r-origin.z, box}, Point{0,r}-origin}
        };
    }

    void measure() {
        extent2 = 0;
        for (const Corner &v : polygon) extent2 = std::max(extent2, norm2(v.x));
        extent2 *= 1+64*eps;
    }

    void clip(Plane p) {
        // A linear inequality holds on the whole polygon iff it holds at
        // every vertex. Bisectors that merely touch a corner make no face.
        auto outside = [&](Point x) {
            double a = p.d.r*x.r, b = p.d.z*x.z;
            return (a+b)-p.b > 16*eps*(std::abs(a)+std::abs(b)+p.b);
        };
        bool cuts = false;
        for (const Corner &v : polygon) {
            if (outside(v.x)) { cuts = true; break; }
        }
        if (!cuts) return;
        reused = false;
        buffer.clear();
        bool out = outside(polygon.back().x);
        for (const Corner &v : polygon) {
            bool next = outside(v.x);
            if (out != next) {
                Point x = intersection(v.incoming, p);
                buffer.push_back({out ? p : v.incoming, x});
            }
            if (!next) buffer.push_back(v);
            out = next;
        }
        if (buffer.size() < 3) throw std::runtime_error("Empty clipped polygon");
        polygon.swap(buffer);
        measure();
    }

    // No site farther than 2*extent can win at any point of this polygon.
    // Visit nearby boxes first so each cut tightens subsequent bounds.
    template<bool broad> void search(int index) {
        const Tree::Node &node = tree.nodes[index];
        // After cropping, a few halo cells reach all the way to the original
        // sphere. Their broad distance bound can cover the entire search tree.
        // Prune a box if it cannot beat the owner at any polygon vertex.
        if (broad && extent2 > norm2(origin) && node.left >= 0) {
            bool possible = false;
            for (const Corner &v : polygon) {
                if (Tree::distance2(origin+v.x, node) <= (1+64*eps)*norm2(v.x)) {
                    possible = true;
                    break;
                }
            }
            if (!possible) return;
        }
        if (node.left < 0) {
            for (int k = node.begin; k < node.end; ++k) {
                int j = tree.order[k];
                if (j != owner && seen[j] != owner && norm2(tree.sites[j]-origin) <= 4*extent2)
                    clip(bisector(j));
            }
            return;
        }
        int a = node.left, b = node.right;
        double da = Tree::distance2(origin, tree.nodes[a]);
        double db = Tree::distance2(origin, tree.nodes[b]);
        if (db < da) { std::swap(a,b); std::swap(da,db); }
        if (da <= 4*extent2) search<broad>(a);
        if (db <= 4*extent2) search<broad>(b);
    }

    void build(int i, int old, const Index *offset, const Index *neighbor,
               const std::vector<int> &replacement, std::vector<HalfEdge> &edges) {
        owner = i;
        origin = tree.sites[i];
        reused = predict(old, offset, neighbor, replacement);
        if (!reused) rectangle();
        else if (wall_seen[domain.sides] != owner) clip(domain.wall(origin, domain.sides));
        measure();
        if (extent2 > norm2(origin)) search<true>(0);
        else search<false>(0);
        auto outside = [&](const Corner &v) { return norm2(origin+v.x) >= domain.inner2; };
        if (std::any_of(polygon.begin(), polygon.end(), outside))
            for (int k = 0; k < domain.sides; ++k)
                if (wall_seen[k] != owner) clip(domain.wall(origin, k));

        // Suppress zero-length diagonals at cocircular sites. Rotate each
        // cycle to a deterministic start, independent of the clipping order.
        int begin = edges.size();
        Point last = polygon.back().x;
        double scale2 = norm2(origin);
        for (const Corner &v : polygon) {
            // A face on the threshold must have the same cutoff when seen
            // from either generator, even when the two cell sizes differ.
            int j = v.incoming.id;
            double size2 = std::max(scale2, j < 0 ? extent2 : norm2(tree.sites[j]));
            double threshold = (128*eps)*(128*eps)*size2;
            double square = norm2(v.x-last);
            if (j >= 0 && square < 1.e-20*size2) {
                // Recompute a marginal diagonal in a common coordinate
                // system. A long thin triangle amplifies the uncertainty
                // in each intersection by its inverse altitude.
                int base = std::min(i,j), other = std::max(i,j);
                auto line = [&](int id) {
                    Point x = tree.sites[base];
                    if (id < 0) return domain.wall(x, -id-1);
                    Point d = tree.sites[id]-x;
                    return Plane{d, .5*norm2(d), id};
                };
                Plane side = line(other);
                auto corner = [&](int id) {
                    Plane p = line(id);
                    if (id >= 0) {
                        double span2 = std::max({norm2(side.d), norm2(p.d), norm2(p.d-side.d)});
                        double det = cross(side.d,p.d);
                        double alt2 = det*det/norm2(side.d);
                        threshold = std::max(threshold, (32*eps)*(32*eps)*span2*span2/alt2);
                    }
                    return intersection(side,p);
                };
                int k = &v-polygon.data(), n = polygon.size();
                Point a = corner(polygon[(k+n-1)%n].incoming.id);
                Point b = corner(polygon[(k+1)%n].incoming.id);
                square = norm2(b-a);
            }
            if (square > threshold) {
                if (j < -domain.sides-1) throw std::runtime_error("Unclipped outer wall");
                edges.push_back({origin+last, j});
            }
            last = v.x;
        }
        auto first = edges.begin()+begin;
        if (edges.end()-first < 3) throw std::runtime_error("Degenerate spherical cell");
        if (size_t(edges.end()-first) != polygon.size()) {
            // A zero-length edge can meet several valid bisectors. Use the
            // two retained constraints just as a subsequent update would.
            auto line = [&](int id) { return id < 0 ? domain.wall(origin, -id-1) : bisector(id); };
            Plane prev = line(edges.back().id);
            for (auto it = first; it != edges.end(); ++it) {
                Plane next = line(it->id);
                it->start = origin+intersection(prev, next);
                prev = next;
            }
            reused = false;
        }
        auto least = std::min_element(first, edges.end(), [](HalfEdge a, HalfEdge b){ return a.id < b.id; });
        std::rotate(first, least, edges.end());
    }
};

// Join corners topologically instead of rounding coordinates on a global
// grid. A very small inner cell and a distant wall can then coexist.
struct Corners {
    std::vector<int> root;
    const std::vector<HalfEdge> &edges;
    Corners(const std::vector<HalfEdge> &e) : root(e.size()), edges(e) {
        std::iota(root.begin(), root.end(), 0);
    }
    int find(int a) {
        while (a != root[a]) a = root[a] = root[root[a]];
        return a;
    }
    void join(int a, int b, double scale2) {
        Point x = edges[a].start, y = edges[b].start;
        if (norm2(x-y) > 1.e-20*std::max({norm2(x), norm2(y), scale2}))
            throw std::runtime_error("Inconsistent reciprocal face endpoints");
        a = find(a);
        b = find(b);
        root[std::max(a,b)] = std::min(a,b);
    }
};

template<class T>
T *array(py::dict &result, const char *key, int size) {
    py::array_t<T> values(size);
    result[key] = values;
    return values.mutable_data();
}

Point *vectors(py::dict &result, const char *key, int size) {
    py::array_t<double> values({size, 2});
    result[key] = values;
    return reinterpret_cast<Point *>(values.mutable_data());
}

py::dict assemble(const Point *sites, const Domain &domain, const std::vector<Index> &offset,
                  const std::vector<HalfEdge> &edges) {
    int n = offset.size()-1, nh = edges.size(), nf = 0;
    py::dict data;
    auto *starts = array<Index>(data, "polygon_offsets", n+1);
    std::copy(offset.begin(), offset.end(), starts);
    auto *faces = array<Index>(data, "polygon_faces", nh);
    auto *neighbors = array<Index>(data, "_neighbors", nh);
    auto *vertices = vectors(data, "polygon_vertices", nh);
    Corners corners(edges);
    auto next = [&](int i, int k) { return int(k+1 == offset[i+1] ? offset[i] : k+1); };

    std::fill(faces, faces+nh, -1);
    for (int i = 0; i < n; ++i) {
        for (int k = offset[i]; k < offset[i+1]; ++k) {
            int j = neighbors[k] = edges[k].id;
            if (j < 0) {
                faces[k] = nf++;
            } else if (j > i) {
                int l = offset[j];
                while (l < offset[j+1] && edges[l].id != i) ++l;
                if (l == offset[j+1] || faces[l] >= 0)
                    throw std::runtime_error("Missing reciprocal Voronoi face");
                faces[k] = faces[l] = nf++;
                corners.join(k, next(j,l), norm2(sites[i]));
                corners.join(next(i,k), l, norm2(sites[i]));
            } else if (faces[k] < 0) {
                throw std::runtime_error("Missing opposite Voronoi face");
            }
        }
    }
    int nv = nf-n+1;  // Euler characteristic of the filled half-disk
    auto *xy = vectors(data, "xy", nv);
    std::vector<int> id(nh);
    int count = 0;
    for (int k = 0; k < nh; ++k) {
        int root = corners.find(k);
        if (root == k) {
            if (count == nv) throw std::runtime_error("Inconsistent spherical topology");
            xy[count] = edges[k].start;
            id[k] = count++;
        } else {
            id[k] = id[root];
        }
    }
    if (count != nv) throw std::runtime_error("Inconsistent spherical topology");
    for (int i = 0; i < n; ++i) {
        for (int k = offset[i]; k < offset[i+1]; ++k) {
            if (edges[k].id == -domain.sides-1)
                xy[id[k]].r = xy[id[next(i,k)]].r = 0;
        }
    }

    auto *left = array<Index>(data, "i", nf);
    auto *right = array<Index>(data, "j", nf);
    auto *kind = array<Index>(data, "kind", nf);
    auto *inside = array<bool>(data, "inside", nf);
    auto *start = array<Index>(data, "start", nf);
    auto *end = array<Index>(data, "end", nf);
    auto *mid = vectors(data, "mid", nf);
    auto *delta = vectors(data, "delta", nf);
    auto *link = vectors(data, "link", nf);
    auto *distance = array<double>(data, "distance", nf);
    auto *bisector = vectors(data, "bisector", nf);
    auto *length = array<double>(data, "length", nf);
    auto *area = array<double>(data, "area", nf);
    auto *normal = vectors(data, "normal", nf);
    auto *face = vectors(data, "face", nf);
    auto *shift = vectors(data, "offset", nf);
    auto *cross_section = array<double>(data, "cross_section", n);
    auto *volume = array<double>(data, "volume", n);
    auto *area_center = vectors(data, "area_center", n);
    auto *center = vectors(data, "center", n);

    for (int i = 0; i < n; ++i) {
        Point origin = sites[i], moment = {}, weighted = {};
        double a = 0, v = 0;
        for (int k = offset[i]; k < offset[i+1]; ++k) {
            int j = edges[k].id, f = faces[k], l = next(i,k);
            Point x = vertices[k] = xy[id[k]], y = xy[id[l]];
            Point d = y-x, m = (x+y)*.5, c = m-origin;
            // Exact planar and R-weighted moments of (site,x,y).
            double t = .5*cross(c,d);
            if (!(t > 0)) throw std::runtime_error("Inverted spherical cell edge");
            a += t;
            v += t*(origin.r+2*c.r/3);
            moment = moment + c*(2*t/3);
            weighted = weighted + (c*(8*origin.r+6*c.r)+d*(.5*d.r))*(t/12);

            if (j >= 0 && j < i) continue;
            left[f] = i;
            right[f] = j < 0 ? i : j;
            inside[f] = j >= 0;
            kind[f] = j >= 0 ? INTERIOR : (j == -domain.sides-1 ? INNER : SPHERE);
            start[f] = id[k];
            end[f] = id[l];
            if (j >= 0) {
                link[f] = sites[j]-origin;
            } else {
                Plane wall = domain.wall(origin, -j-1);
                link[f] = wall.d*(2*wall.b);
            }
            distance[f] = std::sqrt(norm2(link[f]));
            bisector[f] = link[f]*(1/distance[f]);
            mid[f] = m;
            delta[f] = d;
            length[f] = std::sqrt(norm2(d));
            area[f] = tau*m.r*length[f];
            normal[f] = m.r > 0 ? clockwise(d)*(1/length[f]) : bisector[f];
            face[f] = m.r > 0 ? m + d*(d.r/(12*m.r)) : m;
            shift[f] = face[f]-origin-link[f]*.5;
        }
        if (!(v > 0)) throw std::runtime_error("Invalid spherical volume");
        cross_section[i] = a;
        volume[i] = tau*v;
        area_center[i] = origin+moment*(1/a);
        center[i] = origin+weighted*(1/v);
    }
    return data;
}

py::dict build(Array<double> points, Array<double> arc, Array<Index> offsets,
               Array<Index> neighbors, Array<Index> old_index, Array<int> site_order) {
    if (points.ndim() != 2 || points.shape(1) != 2 || arc.ndim() != 2 || arc.shape(1) != 2)
        throw std::invalid_argument("Expected (R,z) sites and wall vertices");
    int n = points.shape(0), segments = arc.shape(0)-1;
    int old_n = std::max(int(offsets.size())-1, 0);
    if (!n || segments < 4 || old_index.size() != n)
        throw std::invalid_argument("Invalid spherical input arrays");
    const auto *x = reinterpret_cast<const Point *>(points.data());
    Domain domain(reinterpret_cast<const Point *>(arc.data()), segments);
    std::vector<int> replacement(old_n, -1);
    for (int i = 0; i < n; ++i) {
        Index old = old_index.data()[i];
        if (old == -1) continue;
        if (old < 0 || old >= old_n || replacement[old] >= 0)
            throw std::invalid_argument("Invalid or repeated old_index entry");
        replacement[old] = i;
    }
    for (int i = 0; i < old_n; ++i) {
        Index a = offsets.data()[i], b = offsets.data()[i+1];
        if (a < 0 || b > neighbors.size() || b-a < 3)
            throw std::invalid_argument("Invalid polygon offsets");
    }
    for (int k = 0; k < neighbors.size(); ++k)
        if (neighbors.data()[k] < -segments-1 || neighbors.data()[k] >= old_n)
            throw std::invalid_argument("Invalid Voronoi neighbor id");

    Tree tree(x, n, site_order);
    Cell cell(domain, tree);
    std::vector<HalfEdge> edges;
    edges.reserve(6*n+2*segments);
    std::vector<Index> offset(n+1);
    int reused = 0;
    for (int i = 0; i < n; ++i) {
        cell.build(i, old_index.data()[i], offsets.data(), neighbors.data(), replacement, edges);
        offset[i+1] = edges.size();
        reused += cell.reused;
    }
    py::dict data = assemble(x, domain, offset, edges);
    if (site_order.size() == 0) {
        site_order = Array<int>(n);
        std::copy(tree.order.begin(), tree.order.end(), site_order.mutable_data());
    }
    data["_site_order"] = site_order;
    data["reused_cells"] = reused;
    return data;
}

PYBIND11_MODULE(_voronoi, m) {
    m.def("build", &build);
}
