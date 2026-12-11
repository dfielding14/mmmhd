// Convex polygon intersections for a local axisymmetric Voronoi remap.
#include <pybind11/numpy.h>
#include <algorithm>
#include <vector>

namespace py = pybind11;
using Index = py::ssize_t;
using Indices = py::array_t<Index, py::array::c_style>;
using Reals = py::array_t<double, py::array::c_style>;

struct Point {
    double r, z;
    Point operator+(Point b) const { return {r + b.r, z + b.z}; }
    Point operator-(Point b) const { return {r - b.r, z - b.z}; }
    Point operator*(double a) const { return {r * a, z * a}; }
    double cross(Point b) const { return r * b.z - z * b.r; }
};

struct Polygon {
    Index cell, begin, end;
    bool receiver;
    Point lo, hi;
};

// Keep vertices to the left of each oriented edge of the CCW receiver.
static void clip(std::vector<Point>& poly, std::vector<Point>& next, Point a, Point b) {
    Point edge = b - a, p = poly.back();
    double u = edge.cross(p - a);
    next.clear();
    for (Point q : poly) {
        double v = edge.cross(q - a);
        if ((u < 0) != (v < 0))
            next.push_back(p + (q - p) * (u / (u - v)));
        if (v >= 0)
            next.push_back(q);
        p = q;
        u = v;
    }
    poly.swap(next);
}

// Integrate R and (R,z) R exactly on a triangle fan. Use coordinates
// relative to a vertex to retain accuracy in tiny cells far from the origin.
static double moments(const std::vector<Point>& poly, Point& center) {
    const Point origin = poly[0];
    Point first{};
    double volume = 0;
    for (size_t k = 2; k < poly.size(); ++k) {
        Point a = poly[k - 1] - origin, b = poly[k] - origin;
        double area = 0.5 * a.cross(b);
        volume += area * (origin.r + (a.r + b.r) / 3);
        first = first + ((a + b) * (4 * origin.r + a.r + b.r) + a * a.r + b * b.r)
                        * (area / 12);
    }
    if (volume > 0)
        center = origin + first * (1 / volume);
    return volume;
}

static py::tuple overlaps(Indices old_cells, Indices old_offsets, Reals old_vertices,
                          Indices new_cells, Indices new_offsets, Reals new_vertices,
                          Index shared) {
    // The first 'shared' entries in the two patches have the same sites in
    // the same order. Two distinct retained sites can never trade volume,
    // since their perpendicular bisector has not moved.
    std::vector<Polygon> boxes;
    auto add = [&](Indices cells, Indices offsets, Reals vertices, bool receiver) {
        auto ids = cells.unchecked<1>();
        auto ends = offsets.unchecked<1>();
        auto xy = vertices.unchecked<2>();
        if (xy.shape(1) != 2)
            throw py::value_error("Expected (R,z) polygon vertices");
        for (Index k = 0; k < ids.size(); ++k) {
            Index i = ids(k);
            if (i < 0 || i >= ends.size() - 1 || ends(i) < 0 ||
                ends(i + 1) > xy.shape(0) || ends(i + 1) - ends(i) < 3)
                throw py::value_error("Invalid remap polygon");
            Point p{xy(ends(i), 0), xy(ends(i), 1)};
            Polygon box{k, ends(i), ends(i + 1), receiver, p, p};
            for (Index j = box.begin + 1; j < box.end; ++j) {
                box.lo.r = std::min(box.lo.r, xy(j, 0));
                box.lo.z = std::min(box.lo.z, xy(j, 1));
                box.hi.r = std::max(box.hi.r, xy(j, 0));
                box.hi.z = std::max(box.hi.z, xy(j, 1));
            }
            boxes.push_back(box);
        }
    };
    add(old_cells, old_offsets, old_vertices, false);
    add(new_cells, new_offsets, new_vertices, true);
    std::sort(boxes.begin(), boxes.end(), [](const Polygon& a, const Polygon& b) {
        return a.lo.r < b.lo.r;
    });
    auto x = old_vertices.unchecked<2>(), y = new_vertices.unchecked<2>();
    std::vector<Index> src, dst;
    std::vector<double> volumes, centers;
    std::vector<Point> poly, next;
    std::vector<const Polygon*> active[2];
    for (const auto& box : boxes) {
        // Sweep in R. Expire boxes once they lie entirely behind the sweep.
        auto& candidates = active[!box.receiver];
        size_t count = 0;
        for (const auto* other : candidates) {
            if (other->hi.r <= box.lo.r)
                continue;
            candidates[count++] = other;
            if (box.lo.z >= other->hi.z || box.hi.z <= other->lo.z)
                continue;
            const Polygon& donor = box.receiver ? *other : box;
            const Polygon& target = box.receiver ? box : *other;
            if (donor.cell < shared && target.cell < shared && donor.cell != target.cell)
                continue;
            poly.clear();
            for (Index k = donor.begin; k < donor.end; ++k)
                poly.push_back({x(k, 0), x(k, 1)});
            Point a{y(target.end - 1, 0), y(target.end - 1, 1)};
            for (Index k = target.begin; k < target.end && poly.size() >= 3; ++k) {
                Point b{y(k, 0), y(k, 1)};
                clip(poly, next, a, b);
                a = b;
            }
            if (poly.size() < 3)
                continue;
            Point center;
            double volume = moments(poly, center);
            if (volume > 0) {
                src.push_back(donor.cell);
                dst.push_back(target.cell);
                volumes.push_back(volume);
                centers.push_back(center.r);
                centers.push_back(center.z);
            }
        }
        candidates.resize(count);
        active[box.receiver].push_back(&box);
    }
    Index n = src.size();
    return py::make_tuple(Indices(n, src.data()), Indices(n, dst.data()),
                          Reals(n, volumes.data()), Reals({n, Index(2)}, centers.data()));
}

PYBIND11_MODULE(_remap, m) {
    m.def("overlaps", &overlaps);
}
