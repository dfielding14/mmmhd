// FP64 spherical R-z hydro. See cylindrical._flux and riemann.hllc for the JAX version.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <pybind11/numpy.h>

namespace py = pybind11;
template<class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using State = std::array<double, 5>;   // rho, vR, vphi, vz, p
using Vec = std::array<double, 2>;

struct Slope {
    double xx = 0., xy = 0., yx = 0., yy = 0.;
    double transition = 0.;
    State gx{}, gy{}, low, high, limit;

    double influence(double area) const {
        return area < transition ? area/transition : 1.;
    }

    void sample(const double *q, const double *neighbor, Vec d, double area) {
        double blend = influence(area);
        double weight = area / (d[0]*d[0] + d[1]*d[1]);
        double wx = weight*d[0], wy = weight*d[1];
        xx += wx*d[0];  xy += wx*d[1];
        yx += wy*d[0];  yy += wy*d[1];
        for (int k = 0; k < 5; ++k) {
            double diff = neighbor[k] - q[k];
            gx[k] += wx*diff;
            gy[k] += wy*diff;
            double value = blend == 1. ? neighbor[k] : q[k]+blend*diff;
            low[k] = std::min(low[k], value);
            high[k] = std::max(high[k], value);
        }
    }

    void solve() {
        // The same pivoted two-by-two solve as hydro._gradients.
        if (std::abs(yx) > xx) {
            std::swap(xx, yx);
            std::swap(xy, yy);
            std::swap(gx, gy);
        }
        if (xx == 0.) return;  // unused halo cell
        double mult = yx/xx;
        double pivot = yy - mult*xy;
        if (pivot == 0.) {
            gx.fill(0.);
            gy.fill(0.);
            return;
        }
        for (int k = 0; k < 5; ++k) {
            gy[k] = (gy[k] - mult*gx[k])/pivot;
            gx[k] = (gx[k] - xy*gy[k])/xx;
        }
    }

    void bound(const double *q, Vec d, double area) {
        double blend = influence(area);
        for (int k = 0; k < 5; ++k) {
            double dq = d[0]*gx[k] + d[1]*gy[k];
            if (dq != 0.) {
                double edge = dq > 0. ? high[k] : low[k];
                double f = (edge - q[k])/dq;
                if (f < 1.) limit[k] = std::min(limit[k], blend == 1. ? f : 1.-blend*(1.-f));
            }
        }
    }

    State trace(const double *q, Vec d, bool fallback) const {
        State side;
        if (fallback) {
            std::copy_n(q, 5, side.begin());
            return side;
        }
        for (int k = 0; k < 5; ++k) {
            side[k] = q[k] + limit[k]*(d[0]*gx[k] + d[1]*gy[k]);
            if (transition > 0.) side[k] = std::clamp(side[k], low[k], high[k]);
        }
        double ratio = std::max(std::abs(side[0]-q[0])/q[0], std::abs(side[4]-q[4])/q[4]);
        double divisor = std::max(1., 1.1*ratio);
        for (int k = 0; k < 5; ++k)
            side[k] = q[k] + (side[k]-q[k])/divisor;
        return side;
    }
};

struct Fan {
    State u, f;
    double vn, sound, pressure;

    Fan(const State &q, Vec n, Vec boost, double gamma) {
        double r = q[0], x = q[1]-boost[0], y = q[3]-boost[1], z = q[2];
        pressure = q[4];
        vn = x*n[0] + y*n[1];
        sound = std::sqrt(gamma*pressure/r);
        u = {r, r*x, r*z, r*y, pressure/(gamma-1.) + .5*(r*x*x + r*y*y + r*z*z)};
        f = {r*vn, u[1]*vn + pressure*n[0], u[2]*vn, u[3]*vn + pressure*n[1],
             (u[4] + pressure)*vn};
    }
};

static State hllc(const State &left, const State &right, Vec n, double speed,
                  double gamma, bool fallback) {
    Vec boost{speed*n[0], speed*n[1]};
    Fan l(left, n, boost, gamma), r(right, n, boost, gamma);
    double sl = std::min(l.vn-l.sound, r.vn-r.sound);
    double sr = std::max(l.vn+l.sound, r.vn+r.sound);
    State f;
    if (sl >= 0.) f = l.f;
    else if (sr <= 0.) f = r.f;
    else {
        double al = l.u[0]*(sl-l.vn), ar = r.u[0]*(sr-r.vn);
        double contact = (r.pressure-l.pressure + al*l.vn - ar*r.vn)/(al-ar);
        double pstar = l.pressure + al*(contact-l.vn);
        if (!fallback && sl < contact && contact < sr && pstar > 0.) {
            const Fan &s = contact >= 0. ? l : r;
            double wave = contact >= 0. ? sl : sr;
            double gap = wave-contact, dv = contact-s.vn;
            double rho = s.u[0]*(wave-s.vn)/gap;
            State star{rho, rho*(s.u[1]/s.u[0] + dv*n[0]), rho*(s.u[2]/s.u[0]),
                       rho*(s.u[3]/s.u[0] + dv*n[1]),
                       ((wave-s.vn)*s.u[4] - s.pressure*s.vn + pstar*contact)/gap};
            for (int k = 0; k < 5; ++k) f[k] = s.f[k] + wave*(star[k]-s.u[k]);
        } else {
            for (int k = 0; k < 5; ++k)
                f[k] = (sr*l.f[k] - sl*r.f[k] + sl*sr*(r.u[k]-l.u[k]))/(sr-sl);
        }
    }
    f[4] += boost[0]*(f[1] + .5*f[0]*boost[0]) + boost[1]*(f[3] + .5*f[0]*boost[1]);
    f[1] += f[0]*boost[0];
    f[3] += f[0]*boost[1];
    return f;
}

static Array<double> flux(Array<double> q_, double gamma, Array<int> i, Array<int> j,
                          Array<bool> inside, Array<double> face_, Array<double> normal_,
                          Array<double> area, Array<double> center_, Array<double> sites_,
                          Array<double> link_, Array<double> speed, Array<bool> troubled,
                          Array<bool> active, bool skip_cut, double taper) {
    auto q = q_.unchecked<2>();
    auto face = face_.unchecked<2>();
    auto normal = normal_.unchecked<2>();
    auto center = center_.unchecked<2>();
    auto sites = sites_.unchecked<2>();
    auto link = link_.unchecked<2>();
    int nc = q.shape(0), nf = i.size();
    if (q.shape(1) != 5 || active.size() != nc || troubled.size() != nc ||
        j.size() != nf || inside.size() != nf || area.size() != nf || speed.size() != nf ||
        face.shape(0) != nf || face.shape(1) != 2 || normal.shape(0) != nf || normal.shape(1) != 2 ||
        center.shape(0) != nc || center.shape(1) != 2 || sites.shape(0) != nc ||
        sites.shape(1) != 2 || link.shape(0) != nf || link.shape(1) != 2)
        throw py::value_error("Inconsistent flux arrays");
    std::vector<Slope> slope(nc);
    std::vector<std::array<Vec, 2>> d(nf);
    // A face crossing the active set requires traces from both sides.
    // Grow the slope mask once, always testing the original active cells.
    std::vector<char> required(active.data(), active.data()+nc);
    bool grow = !skip_cut && std::find(required.begin(), required.end(), 0) != required.end();
    for (int f = 0; f < nf; ++f) {
        int a = i.data()[f], b = j.data()[f];
        if (a < 0 || b < 0 || a >= nc || b >= nc)
            throw py::value_error("Invalid face endpoint");
        if (inside.data()[f] && taper > 0.) {
            double width = taper*area.data()[f];
            slope[a].transition = std::max(slope[a].transition, width);
            slope[b].transition = std::max(slope[b].transition, width);
        }
        if (grow && active.data()[a] != active.data()[b]) required[a] = required[b] = true;
    }
    for (int a = 0; a < nc; ++a) {
        if (!required[a]) continue;
        std::copy_n(&q(a,0), 5, slope[a].low.begin());
        slope[a].high = slope[a].low;
        slope[a].limit.fill(1.);
    }
    // Interior faces only. A halo cell can participate in a slope even
    // when neither endpoint of this particular face is advanced.
    for (int f = 0; f < nf; ++f) {
        if (!inside.data()[f]) continue;
        int a = i.data()[f], b = j.data()[f];
        if (!(required[a] || required[b])) continue;
        for (int k = 0; k < 2; ++k) {
            d[f][0][k] = face(f,k) - center(a,k);
            d[f][1][k] = d[f][0][k] + (center(a,k)-sites(a,k))
                         - (center(b,k)-sites(b,k)) - link(f,k);
        }
        Vec dx{d[f][0][0]-d[f][1][0], d[f][0][1]-d[f][1][1]};
        if (required[a]) slope[a].sample(&q(a,0), &q(b,0), dx, area.data()[f]);
    }
    // Keep the two half-edge passes in the same order as the JAX scatter.
    for (int f = 0; f < nf; ++f) {
        if (!inside.data()[f]) continue;
        int a = i.data()[f], b = j.data()[f];
        if (!required[b]) continue;
        Vec dx{d[f][1][0]-d[f][0][0], d[f][1][1]-d[f][0][1]};
        slope[b].sample(&q(b,0), &q(a,0), dx, area.data()[f]);
    }
    for (int a = 0; a < nc; ++a) if (required[a]) slope[a].solve();
    for (int f = 0; f < nf; ++f) {
        if (!inside.data()[f]) continue;
        int a = i.data()[f], b = j.data()[f];
        if (required[a]) slope[a].bound(&q(a,0), d[f][0], area.data()[f]);
        if (required[b]) slope[b].bound(&q(b,0), d[f][1], area.data()[f]);
    }

    Array<double> out({nf, 5});
    for (int f = 0; f < nf; ++f) {
        int a = i.data()[f], b = j.data()[f];
        double *row = out.mutable_data()+5*f;
        bool advance = skip_cut ? active.data()[a] && active.data()[b]
                                : active.data()[a] || active.data()[b];
        if (!inside.data()[f] || !advance) {
            std::fill_n(row, 5, 0.);
            continue;
        }
        bool fallback = troubled.data()[a] || troubled.data()[b];
        State left = slope[a].trace(&q(a,0), d[f][0], fallback);
        State right = slope[b].trace(&q(b,0), d[f][1], fallback);
        Vec n{normal(f,0), normal(f,1)};
        State result = hllc(left, right, n, speed.data()[f], gamma, fallback);
        result[2] *= face(f,0);
        for (int k = 0; k < 5; ++k) row[k] = result[k]*area.data()[f];
    }
    return out;
}

static Array<double> scatter(Array<double> flux, Array<int> i, Array<int> j,
                             Array<bool> inside, Array<double> phi, Array<double> pf) {
    // Gas energy receives the local drop from face to cell. The two sides
    // share exactly one mass flux, including when one is an inactive buffer.
    int nc = phi.size();
    if (flux.size() != 5*i.size() || j.size() != i.size() || inside.size() != i.size() ||
        pf.size() != i.size())
        throw py::value_error("Inconsistent flux arrays");
    Array<double> out({nc, 5});
    double *rate = out.mutable_data();
    std::fill_n(rate, 5*nc, 0.);
    for (int f = 0; f < i.size(); ++f) {
        int a = i.data()[f], b = j.data()[f];
        if (a < 0 || b < 0 || a >= nc || b >= nc)
            throw py::value_error("Invalid face endpoint");
        const double *row = flux.data() + 5*f;
        for (int k = 0; k < 5; ++k) rate[5*a+k] -= row[k];
        rate[5*a+4] -= row[0]*(pf.data()[f]-phi.data()[a]);
        if (inside.data()[f]) {
            for (int k = 0; k < 5; ++k) rate[5*b+k] += row[k];
            rate[5*b+4] += row[0]*(pf.data()[f]-phi.data()[b]);
        }
    }
    return out;
}

static Array<double> limits(Array<double> q_, Array<double> w_, Array<double> sound,
                            Array<py::ssize_t> i, Array<py::ssize_t> j, Array<bool> inside,
                            Array<double> normal_, Array<double> area, Array<double> bisector_,
                            Array<double> offset_, Array<double> distance, Array<double> swept,
                            Array<double> volume, Array<double> center_, Array<double> h,
                            Array<double> accel_, double cfl) {
    auto q = q_.unchecked<2>();
    auto w = w_.unchecked<2>();
    auto normal = normal_.unchecked<2>();
    auto bisector = bisector_.unchecked<2>();
    auto offset = offset_.unchecked<2>();
    auto center = center_.unchecked<2>();
    auto accel = accel_.unchecked<2>();
    int nc = q.shape(0);
    auto nf = i.size();
    if (q.shape(1) != 5 || w.shape(0) != nc || w.shape(1) != 2 || sound.size() != nc ||
        volume.size() != nc || center.shape(0) != nc || center.shape(1) != 2 ||
        h.size() != nc || accel.shape(0) != nc || accel.shape(1) != 2 ||
        j.size() != nf || inside.size() != nf || area.size() != nf ||
        distance.size() != nf || swept.size() != nf || normal.shape(0) != nf ||
        normal.shape(1) != 2 || offset.shape(0) != nf || offset.shape(1) != 2 ||
        bisector.shape(0) != nf || bisector.shape(1) != 2)
        throw py::value_error("Inconsistent R-z timestep array shapes");
    // Match the two separate bincount sums in cylindrical.timestep.
    std::vector<double> left(nc), right(nc), strain(nc);
    for (int f = 0; f < i.size(); ++f) {
        auto a = i.data()[f], b = j.data()[f];
        if (a < 0 || a >= nc || b < 0 || b >= nc)
            throw py::value_error("Invalid R-z face endpoint");
        double dx = w(a,0)-w(b,0), dy = w(a,1)-w(b,1);
        double speed = 0.;
        if (inside.data()[f] && area.data()[f] > 0.) {
            double vn = .5*((w(a,0)+w(b,0))*bisector(f,0)
                           +(w(a,1)+w(b,1))*bisector(f,1));
            vn += (dx*offset(f,0) + dy*offset(f,1))/distance.data()[f];
            speed = swept.data()[f]*vn/area.data()[f];
        }
        auto signal = [&](int cell) {
            double vn = q(cell,1)*normal(f,0) + q(cell,3)*normal(f,1);
            return sound.data()[cell] + std::abs(vn-speed);
        };
        double rate = area.data()[f]*std::max(signal(a), signal(b));
        double shear = std::sqrt(dx*dx+dy*dy)/distance.data()[f];
        left[a] += rate;
        strain[a] = std::max(strain[a], shear);
        if (inside.data()[f]) {
            right[b] += rate;
            strain[b] = std::max(strain[b], shear);
        }
    }
    Array<double> dt(nc);
    for (int a = 0; a < nc; ++a) {
        double v = q(a,2), r = center(a,0);
        double wave = (left[a]+right[a])/(2.*volume.data()[a]);
        double rate = std::max({wave, strain[a], std::abs(v)/r});
        double x = accel(a,0) + v*v/r, y = accel(a,1);
        double gravity = std::sqrt(x*x+y*y)/h.data()[a];
        dt.mutable_data()[a] = std::min(cfl/rate, cfl*std::sqrt(2./gravity));
    }
    return dt;
}

PYBIND11_MODULE(_rz_flux, module) {
    module.def("flux", &flux);
    module.def("scatter", &scatter);
    module.def("limits", &limits);
}
