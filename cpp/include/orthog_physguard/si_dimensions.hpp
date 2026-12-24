// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
#ifndef ORTHOG_PHYSGUARD_SI_DIMENSIONS_HPP
#define ORTHOG_PHYSGUARD_SI_DIMENSIONS_HPP

#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orthog_physguard {
namespace si {

// Exact 7D orthogonal SI base exponent vector:
//   [0]=M (kg), [1]=L (m), [2]=T (s), [3]=Theta (K),
//   [4]=I (A),  [5]=N (mol), [6]=J (cd)
struct DimVec {
    std::array<int, 7> exp{{0, 0, 0, 0, 0, 0, 0}};

    static constexpr DimVec dimensionless() noexcept {
        return DimVec{{0, 0, 0, 0, 0, 0, 0}};
    }

    bool operator==(const DimVec& other) const noexcept {
        return exp == other.exp;
    }

    bool operator!=(const DimVec& other) const noexcept {
        return exp != other.exp;
    }

    DimVec operator+(const DimVec& other) const noexcept {
        DimVec out;
        for (size_t i = 0; i < 7; ++i) {
            out.exp[i] = exp[i] + other.exp[i];
        }
        return out;
    }

    DimVec operator-(const DimVec& other) const noexcept {
        DimVec out;
        for (size_t i = 0; i < 7; ++i) {
            out.exp[i] = exp[i] - other.exp[i];
        }
        return out;
    }

    DimVec pow(int p) const noexcept {
        DimVec out;
        for (size_t i = 0; i < 7; ++i) {
            out.exp[i] = exp[i] * p;
        }
        return out;
    }

    bool is_dimensionless() const noexcept {
        for (int v : exp) {
            if (v != 0) {
                return false;
            }
        }
        return true;
    }

    std::string to_string() const {
        static constexpr const char* kNames[7] = {"M", "L", "T", "Theta", "I", "N", "J"};
        std::ostringstream oss;
        bool any = false;
        oss << "[";
        for (size_t i = 0; i < 7; ++i) {
            if (exp[i] == 0) {
                continue;
            }
            if (any) {
                oss << " ";
            }
            oss << kNames[i];
            if (exp[i] != 1) {
                oss << "^" << exp[i];
            }
            any = true;
        }
        if (!any) {
            oss << "1";
        }
        oss << "]";
        return oss.str();
    }
};

struct VerificationResult {
    bool valid = false;
    DimVec dims = DimVec::dimensionless();
    bool is_zero_literal = false;
    std::string error;
};

// Comprehensive physical quantity catalog across Mechanics, Fluids,
// Thermodynamics, Electromagnetism, and Chemistry/Radiation.
inline const std::unordered_map<std::string, DimVec>& default_catalog() {
    static const std::unordered_map<std::string, DimVec> catalog = {
        // ---- Dimensionless ----
        {"pi",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Re",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Ma",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Pr",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Nu",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Gr",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Ra",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"f_fric",        {{0, 0, 0, 0, 0, 0, 0}}},
        {"eta",           {{0, 0, 0, 0, 0, 0, 0}}},
        {"eps",           {{0, 0, 0, 0, 0, 0, 0}}},
        {"gamma",         {{0, 0, 0, 0, 0, 0, 0}}},
        {"Cd",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"Cl",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"COP",           {{0, 0, 0, 0, 0, 0, 0}}},
        {"eff",           {{0, 0, 0, 0, 0, 0, 0}}},
        {"strain",        {{0, 0, 0, 0, 0, 0, 0}}},
        {"rad",           {{0, 0, 0, 0, 0, 0, 0}}},
        {"sr",            {{0, 0, 0, 0, 0, 0, 0}}},
        {"angle",         {{0, 0, 0, 0, 0, 0, 0}}},
        {"ratio",         {{0, 0, 0, 0, 0, 0, 0}}},
        {"dimless",       {{0, 0, 0, 0, 0, 0, 0}}},

        // ---- Mechanics ----
        {"m",             {{1, 0, 0, 0, 0, 0, 0}}},
        {"m0",            {{1, 0, 0, 0, 0, 0, 0}}},
        {"m1",            {{1, 0, 0, 0, 0, 0, 0}}},
        {"m2",            {{1, 0, 0, 0, 0, 0, 0}}},
        {"dm",            {{1, 0, 0, 0, 0, 0, 0}}},
        {"M",             {{1, 0, 0, 0, 0, 0, 0}}},
        {"mass",          {{1, 0, 0, 0, 0, 0, 0}}},
        {"kg",            {{1, 0, 0, 0, 0, 0, 0}}},

        {"L",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"l",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"x",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"x0",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"x1",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"x2",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"dx",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"y",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"z",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"z1",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"z2",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"h",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"h1",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"h2",            {{0, 1, 0, 0, 0, 0, 0}}},
        {"r",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"d",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"D",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"s",             {{0, 1, 0, 0, 0, 0, 0}}},
        {"length",        {{0, 1, 0, 0, 0, 0, 0}}},
        {"height",        {{0, 1, 0, 0, 0, 0, 0}}},
        {"depth",         {{0, 1, 0, 0, 0, 0, 0}}},
        {"width",         {{0, 1, 0, 0, 0, 0, 0}}},
        {"meter",         {{0, 1, 0, 0, 0, 0, 0}}},
        {"lambda",        {{0, 1, 0, 0, 0, 0, 0}}},
        {"wavelength",    {{0, 1, 0, 0, 0, 0, 0}}},

        {"A_area",        {{0, 2, 0, 0, 0, 0, 0}}},
        {"A1",            {{0, 2, 0, 0, 0, 0, 0}}},
        {"A2",            {{0, 2, 0, 0, 0, 0, 0}}},
        {"area",          {{0, 2, 0, 0, 0, 0, 0}}},
        {"V_vol",         {{0, 3, 0, 0, 0, 0, 0}}},
        {"vol",           {{0, 3, 0, 0, 0, 0, 0}}},
        {"volume",        {{0, 3, 0, 0, 0, 0, 0}}},

        {"t",             {{0, 0, 1, 0, 0, 0, 0}}},
        {"t0",            {{0, 0, 1, 0, 0, 0, 0}}},
        {"t1",            {{0, 0, 1, 0, 0, 0, 0}}},
        {"t2",            {{0, 0, 1, 0, 0, 0, 0}}},
        {"dt",            {{0, 0, 1, 0, 0, 0, 0}}},
        {"tau",           {{0, 0, 1, 0, 0, 0, 0}}},
        {"time",          {{0, 0, 1, 0, 0, 0, 0}}},
        {"period",        {{0, 0, 1, 0, 0, 0, 0}}},
        {"sec",           {{0, 0, 1, 0, 0, 0, 0}}},

        {"v",             {{0, 1, -1, 0, 0, 0, 0}}},
        {"v0",            {{0, 1, -1, 0, 0, 0, 0}}},
        {"v1",            {{0, 1, -1, 0, 0, 0, 0}}},
        {"v2",            {{0, 1, -1, 0, 0, 0, 0}}},
        {"u",             {{0, 1, -1, 0, 0, 0, 0}}},
        {"c",             {{0, 1, -1, 0, 0, 0, 0}}},
        {"velocity",      {{0, 1, -1, 0, 0, 0, 0}}},
        {"speed",         {{0, 1, -1, 0, 0, 0, 0}}},

        {"a",             {{0, 1, -2, 0, 0, 0, 0}}},
        {"g",             {{0, 1, -2, 0, 0, 0, 0}}},
        {"accel",         {{0, 1, -2, 0, 0, 0, 0}}},
        {"acceleration",  {{0, 1, -2, 0, 0, 0, 0}}},

        {"F",             {{1, 1, -2, 0, 0, 0, 0}}},
        {"F1",            {{1, 1, -2, 0, 0, 0, 0}}},
        {"F2",            {{1, 1, -2, 0, 0, 0, 0}}},
        {"F_net",         {{1, 1, -2, 0, 0, 0, 0}}},
        {"force",         {{1, 1, -2, 0, 0, 0, 0}}},
        {"N",             {{1, 1, -2, 0, 0, 0, 0}}},
        {"newton",        {{1, 1, -2, 0, 0, 0, 0}}},

        {"p_mom",         {{1, 1, -1, 0, 0, 0, 0}}},
        {"momentum",      {{1, 1, -1, 0, 0, 0, 0}}},
        {"impulse",       {{1, 1, -1, 0, 0, 0, 0}}},

        {"E",             {{1, 2, -2, 0, 0, 0, 0}}},
        {"KE",            {{1, 2, -2, 0, 0, 0, 0}}},
        {"PE",            {{1, 2, -2, 0, 0, 0, 0}}},
        {"U",             {{1, 2, -2, 0, 0, 0, 0}}},
        {"W_work",        {{1, 2, -2, 0, 0, 0, 0}}},
        {"work",          {{1, 2, -2, 0, 0, 0, 0}}},
        {"energy",        {{1, 2, -2, 0, 0, 0, 0}}},
        {"torque",        {{1, 2, -2, 0, 0, 0, 0}}},
        {"J",             {{1, 2, -2, 0, 0, 0, 0}}},
        {"joule",         {{1, 2, -2, 0, 0, 0, 0}}},

        {"power",         {{1, 2, -3, 0, 0, 0, 0}}},
        {"P_mech",        {{1, 2, -3, 0, 0, 0, 0}}},
        {"P_elec",        {{1, 2, -3, 0, 0, 0, 0}}},
        {"P_th",          {{1, 2, -3, 0, 0, 0, 0}}},
        {"W_comp",        {{1, 2, -3, 0, 0, 0, 0}}},
        {"W",             {{1, 2, -3, 0, 0, 0, 0}}},
        {"watt",          {{1, 2, -3, 0, 0, 0, 0}}},

        {"k_spring",      {{1, 0, -2, 0, 0, 0, 0}}},
        {"stiffness",     {{1, 0, -2, 0, 0, 0, 0}}},
        {"omega",         {{0, 0, -1, 0, 0, 0, 0}}},
        {"f_freq",        {{0, 0, -1, 0, 0, 0, 0}}},
        {"freq",          {{0, 0, -1, 0, 0, 0, 0}}},
        {"Hz",            {{0, 0, -1, 0, 0, 0, 0}}},
        {"alpha_ang",     {{0, 0, -2, 0, 0, 0, 0}}},
        {"I_inertia",     {{1, 2, 0, 0, 0, 0, 0}}},
        {"L_ang",         {{1, 2, -1, 0, 0, 0, 0}}},
        {"h_planck",      {{1, 2, -1, 0, 0, 0, 0}}},
        {"action",        {{1, 2, -1, 0, 0, 0, 0}}},
        {"G_grav",        {{-1, 3, -2, 0, 0, 0, 0}}},
        {"wavenumber",    {{0, -1, 0, 0, 0, 0, 0}}},

        // ---- Fluids ----
        {"P",             {{1, -1, -2, 0, 0, 0, 0}}},
        {"p",             {{1, -1, -2, 0, 0, 0, 0}}},
        {"P1",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"P2",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"p1",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"p2",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"P_s",           {{1, -1, -2, 0, 0, 0, 0}}},
        {"P_t",           {{1, -1, -2, 0, 0, 0, 0}}},
        {"dP",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"pressure",      {{1, -1, -2, 0, 0, 0, 0}}},
        {"Pa",            {{1, -1, -2, 0, 0, 0, 0}}},
        {"pascal",        {{1, -1, -2, 0, 0, 0, 0}}},
        {"stress",        {{1, -1, -2, 0, 0, 0, 0}}},
        {"tau_shear",     {{1, -1, -2, 0, 0, 0, 0}}},
        {"rho",           {{1, -3, 0, 0, 0, 0, 0}}},
        {"density",       {{1, -3, 0, 0, 0, 0, 0}}},
        {"v_spec",        {{-1, 3, 0, 0, 0, 0, 0}}},
        {"mu",            {{1, -1, -1, 0, 0, 0, 0}}},
        {"dyn_visc",      {{1, -1, -1, 0, 0, 0, 0}}},
        {"viscosity",     {{1, -1, -1, 0, 0, 0, 0}}},
        {"nu",            {{0, 2, -1, 0, 0, 0, 0}}},
        {"kin_visc",      {{0, 2, -1, 0, 0, 0, 0}}},
        {"mdot",          {{1, 0, -1, 0, 0, 0, 0}}},
        {"m_dot",         {{1, 0, -1, 0, 0, 0, 0}}},
        {"mass_flow",     {{1, 0, -1, 0, 0, 0, 0}}},
        {"Q_vol",         {{0, 3, -1, 0, 0, 0, 0}}},
        {"V_dot",         {{0, 3, -1, 0, 0, 0, 0}}},
        {"vol_flow",      {{0, 3, -1, 0, 0, 0, 0}}},
        {"sigma_surf",    {{1, 0, -2, 0, 0, 0, 0}}},
        {"specific_wt",   {{1, -2, -2, 0, 0, 0, 0}}},

        // ---- Thermodynamics ----
        {"T",             {{0, 0, 0, 1, 0, 0, 0}}},
        {"T1",            {{0, 0, 0, 1, 0, 0, 0}}},
        {"T2",            {{0, 0, 0, 1, 0, 0, 0}}},
        {"T_h",           {{0, 0, 0, 1, 0, 0, 0}}},
        {"T_c",           {{0, 0, 0, 1, 0, 0, 0}}},
        {"T_s",           {{0, 0, 0, 1, 0, 0, 0}}},
        {"T_inf",         {{0, 0, 0, 1, 0, 0, 0}}},
        {"T_amb",         {{0, 0, 0, 1, 0, 0, 0}}},
        {"dT",            {{0, 0, 0, 1, 0, 0, 0}}},
        {"LMTD",          {{0, 0, 0, 1, 0, 0, 0}}},
        {"temp",          {{0, 0, 0, 1, 0, 0, 0}}},
        {"temperature",   {{0, 0, 0, 1, 0, 0, 0}}},
        {"K",             {{0, 0, 0, 1, 0, 0, 0}}},
        {"kelvin",        {{0, 0, 0, 1, 0, 0, 0}}},
        {"Q",             {{1, 2, -2, 0, 0, 0, 0}}},
        {"Q_in",          {{1, 2, -2, 0, 0, 0, 0}}},
        {"Q_out",         {{1, 2, -2, 0, 0, 0, 0}}},
        {"heat",          {{1, 2, -2, 0, 0, 0, 0}}},
        {"Q_dot",         {{1, 2, -3, 0, 0, 0, 0}}},
        {"Qdot",          {{1, 2, -3, 0, 0, 0, 0}}},
        {"Q_evap",        {{1, 2, -3, 0, 0, 0, 0}}},
        {"Q_cond",        {{1, 2, -3, 0, 0, 0, 0}}},
        {"heat_rate",     {{1, 2, -3, 0, 0, 0, 0}}},
        {"q_flux",        {{1, 0, -3, 0, 0, 0, 0}}},
        {"heat_flux",     {{1, 0, -3, 0, 0, 0, 0}}},
        {"H",             {{1, 2, -2, 0, 0, 0, 0}}},
        {"enthalpy",      {{1, 2, -2, 0, 0, 0, 0}}},
        {"h_spec",        {{0, 2, -2, 0, 0, 0, 0}}},
        {"S",             {{1, 2, -2, -1, 0, 0, 0}}},
        {"entropy",       {{1, 2, -2, -1, 0, 0, 0}}},
        {"s_spec",        {{0, 2, -2, -1, 0, 0, 0}}},
        {"cp",            {{0, 2, -2, -1, 0, 0, 0}}},
        {"cv",            {{0, 2, -2, -1, 0, 0, 0}}},
        {"c_p",           {{0, 2, -2, -1, 0, 0, 0}}},
        {"c_v",           {{0, 2, -2, -1, 0, 0, 0}}},
        {"C_th",          {{1, 2, -2, -1, 0, 0, 0}}},
        {"k_th",          {{1, 1, -3, -1, 0, 0, 0}}},
        {"k_cond",        {{1, 1, -3, -1, 0, 0, 0}}},
        {"thermal_cond",  {{1, 1, -3, -1, 0, 0, 0}}},
        {"h_conv",        {{1, 0, -3, -1, 0, 0, 0}}},
        {"htc",           {{1, 0, -3, -1, 0, 0, 0}}},
        {"UA",            {{1, 2, -3, -1, 0, 0, 0}}},
        {"R_th",          {{-1, -2, 3, 1, 0, 0, 0}}},
        {"R_gas",         {{1, 2, -2, -1, 0, -1, 0}}},
        {"R_spec",        {{0, 2, -2, -1, 0, 0, 0}}},
        {"k_B",           {{1, 2, -2, -1, 0, 0, 0}}},
        {"sigma_SB",      {{1, 0, -3, -4, 0, 0, 0}}},
        {"alpha_th",      {{0, 2, -1, 0, 0, 0, 0}}},

        // ---- Electromagnetism ----
        {"I",             {{0, 0, 0, 0, 1, 0, 0}}},
        {"I1",            {{0, 0, 0, 0, 1, 0, 0}}},
        {"I2",            {{0, 0, 0, 0, 1, 0, 0}}},
        {"I3",            {{0, 0, 0, 0, 1, 0, 0}}},
        {"current",       {{0, 0, 0, 0, 1, 0, 0}}},
        {"A",             {{0, 0, 0, 0, 1, 0, 0}}},
        {"amp",           {{0, 0, 0, 0, 1, 0, 0}}},
        {"q",             {{0, 0, 1, 0, 1, 0, 0}}},
        {"q1",            {{0, 0, 1, 0, 1, 0, 0}}},
        {"q2",            {{0, 0, 1, 0, 1, 0, 0}}},
        {"charge",        {{0, 0, 1, 0, 1, 0, 0}}},
        {"coulomb",       {{0, 0, 1, 0, 1, 0, 0}}},
        {"V",             {{1, 2, -3, 0, -1, 0, 0}}},
        {"V1",            {{1, 2, -3, 0, -1, 0, 0}}},
        {"V2",            {{1, 2, -3, 0, -1, 0, 0}}},
        {"V_s",           {{1, 2, -3, 0, -1, 0, 0}}},
        {"voltage",       {{1, 2, -3, 0, -1, 0, 0}}},
        {"emf",           {{1, 2, -3, 0, -1, 0, 0}}},
        {"volt",          {{1, 2, -3, 0, -1, 0, 0}}},
        {"R_e",           {{1, 2, -3, 0, -2, 0, 0}}},
        {"R_ohm",         {{1, 2, -3, 0, -2, 0, 0}}},
        {"R1",            {{1, 2, -3, 0, -2, 0, 0}}},
        {"R2",            {{1, 2, -3, 0, -2, 0, 0}}},
        {"R_load",        {{1, 2, -3, 0, -2, 0, 0}}},
        {"resistance",    {{1, 2, -3, 0, -2, 0, 0}}},
        {"ohm",           {{1, 2, -3, 0, -2, 0, 0}}},
        {"G_cond",        {{-1, -2, 3, 0, 2, 0, 0}}},
        {"siemens",       {{-1, -2, 3, 0, 2, 0, 0}}},
        {"C_cap",         {{-1, -2, 4, 0, 2, 0, 0}}},
        {"capacitance",   {{-1, -2, 4, 0, 2, 0, 0}}},
        {"farad",         {{-1, -2, 4, 0, 2, 0, 0}}},
        {"L_ind",         {{1, 2, -2, 0, -2, 0, 0}}},
        {"inductance",    {{1, 2, -2, 0, -2, 0, 0}}},
        {"henry",         {{1, 2, -2, 0, -2, 0, 0}}},
        {"E_field",       {{1, 1, -3, 0, -1, 0, 0}}},
        {"B",             {{1, 0, -2, 0, -1, 0, 0}}},
        {"B_field",       {{1, 0, -2, 0, -1, 0, 0}}},
        {"tesla",         {{1, 0, -2, 0, -1, 0, 0}}},
        {"Phi_B",         {{1, 2, -2, 0, -1, 0, 0}}},
        {"weber",         {{1, 2, -2, 0, -1, 0, 0}}},
        {"H_field",       {{0, -1, 0, 0, 1, 0, 0}}},
        {"D_field",       {{0, -2, 1, 0, 1, 0, 0}}},
        {"J_curr",        {{0, -2, 0, 0, 1, 0, 0}}},
        {"eps_0",         {{-1, -3, 4, 0, 2, 0, 0}}},
        {"mu_0",          {{1, 1, -2, 0, -2, 0, 0}}},
        {"k_e",           {{1, 3, -4, 0, -2, 0, 0}}},
        {"rho_elec",      {{1, 3, -3, 0, -2, 0, 0}}},

        // ---- Chemistry & Radiation ----
        {"n",             {{0, 0, 0, 0, 0, 1, 0}}},
        {"n_mol",         {{0, 0, 0, 0, 0, 1, 0}}},
        {"mol",           {{0, 0, 0, 0, 0, 1, 0}}},
        {"amount",        {{0, 0, 0, 0, 0, 1, 0}}},
        {"M_molar",       {{1, 0, 0, 0, 0, -1, 0}}},
        {"molar_mass",    {{1, 0, 0, 0, 0, -1, 0}}},
        {"conc",          {{0, -3, 0, 0, 0, 1, 0}}},
        {"molarity",      {{0, -3, 0, 0, 0, 1, 0}}},
        {"mu_chem",       {{1, 2, -2, 0, 0, -1, 0}}},
        {"molar_energy",  {{1, 2, -2, 0, 0, -1, 0}}},
        {"molar_entropy", {{1, 2, -2, -1, 0, -1, 0}}},
        {"N_A",           {{0, 0, 0, 0, 0, -1, 0}}},
        {"I_v",           {{0, 0, 0, 0, 0, 0, 1}}},
        {"cd",            {{0, 0, 0, 0, 0, 0, 1}}},
        {"candela",       {{0, 0, 0, 0, 0, 0, 1}}},
        {"Phi_v",         {{0, 0, 0, 0, 0, 0, 1}}},
        {"lumen",         {{0, 0, 0, 0, 0, 0, 1}}},
        {"E_v",           {{0, -2, 0, 0, 0, 0, 1}}},
        {"lux",           {{0, -2, 0, 0, 0, 0, 1}}},
        {"irradiance",    {{1, 0, -3, 0, 0, 0, 0}}},
        {"I_rad",         {{1, 0, -3, 0, 0, 0, 0}}},
        {"gray",          {{0, 2, -2, 0, 0, 0, 0}}},
        {"sievert",       {{0, 2, -2, 0, 0, 0, 0}}},
        {"becquerel",     {{0, 0, -1, 0, 0, 0, 0}}},
        {"E_photon",      {{1, 2, -2, 0, 0, 0, 0}}}
    };
    return catalog;
}

namespace detail {

enum class TokKind {
    End,
    Number,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Equal,
    LParen,
    RParen
};

struct Token {
    TokKind kind = TokKind::End;
    std::string text;
    double number_val = 0.0;
    bool is_integer = false;
    int int_val = 0;
    size_t pos = 0;
};

struct ExprVal {
    DimVec dims = DimVec::dimensionless();
    bool is_zero_literal = false;
    bool is_numeric_const = false;
    double numeric_val = 0.0;
};

class Lexer {
public:
    explicit Lexer(const std::string& input) : s_(input), i_(0) {}

    std::vector<Token> tokenize() {
        std::vector<Token> tokens;
        while (i_ < s_.size()) {
            const char ch = s_[i_];
            if (std::isspace(static_cast<unsigned char>(ch))) {
                ++i_;
                continue;
            }
            const size_t start = i_;
            if (ch == '+') { tokens.push_back({TokKind::Plus, "+", 0, false, 0, start}); ++i_; }
            else if (ch == '-') { tokens.push_back({TokKind::Minus, "-", 0, false, 0, start}); ++i_; }
            else if (ch == '*') { tokens.push_back({TokKind::Star, "*", 0, false, 0, start}); ++i_; }
            else if (ch == '/') { tokens.push_back({TokKind::Slash, "/", 0, false, 0, start}); ++i_; }
            else if (ch == '^') { tokens.push_back({TokKind::Caret, "^", 0, false, 0, start}); ++i_; }
            else if (ch == '=') { tokens.push_back({TokKind::Equal, "=", 0, false, 0, start}); ++i_; }
            else if (ch == '(') { tokens.push_back({TokKind::LParen, "(", 0, false, 0, start}); ++i_; }
            else if (ch == ')') { tokens.push_back({TokKind::RParen, ")", 0, false, 0, start}); ++i_; }
            else if (std::isdigit(static_cast<unsigned char>(ch)) || ch == '.') {
                bool has_dot = false;
                bool has_exp = false;
                while (i_ < s_.size()) {
                    const char c = s_[i_];
                    if (std::isdigit(static_cast<unsigned char>(c))) {
                        ++i_;
                    } else if (c == '.' && !has_dot && !has_exp) {
                        has_dot = true;
                        ++i_;
                    } else if ((c == 'e' || c == 'E') && !has_exp) {
                        has_exp = true;
                        ++i_;
                        if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) {
                            ++i_;
                        }
                    } else {
                        break;
                    }
                }
                const std::string num_str = s_.substr(start, i_ - start);
                size_t parsed = 0;
                double val = 0.0;
                try {
                    val = std::stod(num_str, &parsed);
                } catch (...) {
                    throw std::runtime_error("Invalid numeric literal '" + num_str + "' at pos " + std::to_string(start));
                }
                if (parsed != num_str.size()) {
                    throw std::runtime_error("Malformed numeric literal '" + num_str + "' at pos " + std::to_string(start));
                }
                const bool is_int = (!has_dot && !has_exp &&
                                     val >= static_cast<double>(std::numeric_limits<int>::min()) &&
                                     val <= static_cast<double>(std::numeric_limits<int>::max()));
                tokens.push_back({TokKind::Number, num_str, val, is_int,
                                  is_int ? static_cast<int>(std::llround(val)) : 0, start});
            } else if (std::isalpha(static_cast<unsigned char>(ch)) || ch == '_') {
                while (i_ < s_.size() &&
                       (std::isalnum(static_cast<unsigned char>(s_[i_])) || s_[i_] == '_')) {
                    ++i_;
                }
                tokens.push_back({TokKind::Ident, s_.substr(start, i_ - start), 0, false, 0, start});
            } else {
                throw std::runtime_error(
                    std::string("Unexpected character '") + ch + "' at pos " + std::to_string(start));
            }
        }
        tokens.push_back({TokKind::End, "", 0, false, 0, s_.size()});
        return tokens;
    }

private:
    const std::string& s_;
    size_t i_;
};

// Grammar (strict operator precedence, right-associative ^):
//   equation := add_expr ('=' add_expr)*
//   add_expr := mul_expr (('+' | '-') mul_expr)*
//   mul_expr := unary (('*' | '/') unary)*
//   unary    := ('+' | '-') unary | power
//   power    := primary ('^' unary)?
//   primary  := NUMBER | IDENT | '(' add_expr ')'
class Parser {
public:
    Parser(
        const std::vector<Token>& tokens,
        const std::unordered_map<std::string, DimVec>& catalog,
        const std::unordered_map<std::string, DimVec>* overrides
    ) : tokens_(tokens), pos_(0), catalog_(catalog), overrides_(overrides) {}

    VerificationResult parse_equation() {
        if (peek().kind == TokKind::End) {
            return {false, DimVec::dimensionless(), false, "Empty expression"};
        }
        ExprVal lhs = parse_add();
        bool resolved_nonzero = !lhs.is_zero_literal;
        DimVec canonical = lhs.dims;

        while (peek().kind == TokKind::Equal) {
            consume();
            ExprVal rhs = parse_add();
            if (!lhs.is_zero_literal && !rhs.is_zero_literal && lhs.dims != rhs.dims) {
                return {false, lhs.dims, false,
                        "Equation dimensional mismatch: LHS " + lhs.dims.to_string() +
                        " != RHS " + rhs.dims.to_string()};
            }
            if (resolved_nonzero && !rhs.is_zero_literal && canonical != rhs.dims) {
                return {false, canonical, false,
                        "Equation dimensional mismatch: LHS " + canonical.to_string() +
                        " != RHS " + rhs.dims.to_string()};
            }
            if (!resolved_nonzero && !rhs.is_zero_literal) {
                canonical = rhs.dims;
                resolved_nonzero = true;
            }
            lhs = rhs;
        }

        if (peek().kind != TokKind::End) {
            return {false, canonical, false,
                    "Unexpected trailing token '" + peek().text + "' at pos " +
                    std::to_string(peek().pos)};
        }

        return {true, canonical, !resolved_nonzero, ""};
    }

private:
    const Token& peek() const noexcept { return tokens_[pos_]; }
    const Token& consume() noexcept { return tokens_[pos_++]; }

    ExprVal parse_add() {
        ExprVal acc = parse_mul();
        while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            const Token op = consume();
            ExprVal rhs = parse_mul();
            // Additive identity 0 belongs to every SI vector space.
            if (acc.is_zero_literal && rhs.is_zero_literal) {
                acc = {DimVec::dimensionless(), true,
                       acc.is_numeric_const && rhs.is_numeric_const, 0.0};
            } else if (acc.is_zero_literal) {
                const bool both_const = acc.is_numeric_const && rhs.is_numeric_const;
                const double val = (op.kind == TokKind::Plus) ? rhs.numeric_val : -rhs.numeric_val;
                acc = {rhs.dims, false, both_const, val};
            } else if (rhs.is_zero_literal) {
                acc.is_numeric_const = acc.is_numeric_const && rhs.is_numeric_const;
            } else {
                if (acc.dims != rhs.dims) {
                    throw std::runtime_error(
                        "Incompatible dimensions for '" + op.text + "': " +
                        acc.dims.to_string() + " vs " + rhs.dims.to_string());
                }
                const bool both_const = acc.is_numeric_const && rhs.is_numeric_const;
                const double val = (op.kind == TokKind::Plus)
                                       ? (acc.numeric_val + rhs.numeric_val)
                                       : (acc.numeric_val - rhs.numeric_val);
                acc = {acc.dims, false, both_const, both_const ? val : 0.0};
            }
        }
        return acc;
    }

    ExprVal parse_mul() {
        ExprVal acc = parse_unary();
        while (peek().kind == TokKind::Star || peek().kind == TokKind::Slash) {
            const Token op = consume();
            ExprVal rhs = parse_unary();
            if (op.kind == TokKind::Star) {
                const bool is_zero = acc.is_zero_literal || rhs.is_zero_literal;
                const bool is_const = acc.is_numeric_const && rhs.is_numeric_const;
                const DimVec d = is_zero ? DimVec::dimensionless() : (acc.dims + rhs.dims);
                acc = {d, is_zero, is_const, is_const ? (acc.numeric_val * rhs.numeric_val) : 0.0};
            } else {
                if (rhs.is_zero_literal || (rhs.is_numeric_const && rhs.numeric_val == 0.0)) {
                    throw std::runtime_error("Division by literal zero");
                }
                const bool is_zero = acc.is_zero_literal;
                const bool is_const = acc.is_numeric_const && rhs.is_numeric_const;
                const DimVec d = is_zero ? DimVec::dimensionless() : (acc.dims - rhs.dims);
                acc = {d, is_zero, is_const, is_const ? (acc.numeric_val / rhs.numeric_val) : 0.0};
            }
        }
        return acc;
    }

    ExprVal parse_unary() {
        if (peek().kind == TokKind::Plus) {
            consume();
            return parse_unary();
        }
        if (peek().kind == TokKind::Minus) {
            consume();
            ExprVal v = parse_unary();
            if (v.is_numeric_const) {
                v.numeric_val = -v.numeric_val;
            }
            return v;
        }
        return parse_power();
    }

    ExprVal parse_power() {
        ExprVal base = parse_primary();
        if (peek().kind == TokKind::Caret) {
            consume();
            ExprVal exp_val = parse_unary();
            if (!exp_val.is_numeric_const || !exp_val.dims.is_dimensionless()) {
                throw std::runtime_error("Exponent must be a dimensionless integer constant");
            }
            const double rounded = std::round(exp_val.numeric_val);
            if (std::abs(exp_val.numeric_val - rounded) > 1e-12 ||
                rounded < -1000.0 || rounded > 1000.0) {
                throw std::runtime_error(
                    "Exponent must be an exact integer in [-1000, 1000], got " +
                    std::to_string(exp_val.numeric_val));
            }
            const int p = static_cast<int>(std::llround(rounded));
            if (base.is_zero_literal) {
                if (p < 0) {
                    throw std::runtime_error("Zero raised to a negative integer power");
                }
                if (p == 0) {
                    return {DimVec::dimensionless(), false, true, 1.0};
                }
                return {DimVec::dimensionless(), true, true, 0.0};
            }
            const bool is_const = base.is_numeric_const;
            const double num = is_const ? std::pow(base.numeric_val, p) : 0.0;
            return {base.dims.pow(p), false, is_const, num};
        }
        return base;
    }

    ExprVal parse_primary() {
        const Token& tok = peek();
        if (tok.kind == TokKind::Number) {
            consume();
            const bool is_zero = (tok.number_val == 0.0);
            return {DimVec::dimensionless(), is_zero, true, tok.number_val};
        }
        if (tok.kind == TokKind::Ident) {
            consume();
            if (overrides_ != nullptr) {
                const auto it = overrides_->find(tok.text);
                if (it != overrides_->end()) {
                    return {it->second, false, false, 0.0};
                }
            }
            const auto it = catalog_.find(tok.text);
            if (it == catalog_.end()) {
                throw std::runtime_error("Unknown physical symbol '" + tok.text + "'");
            }
            return {it->second, false, false, 0.0};
        }
        if (tok.kind == TokKind::LParen) {
            consume();
            ExprVal inside = parse_add();
            if (peek().kind != TokKind::RParen) {
                throw std::runtime_error(
                    "Missing closing ')' at pos " + std::to_string(peek().pos));
            }
            consume();
            return inside;
        }
        throw std::runtime_error(
            "Unexpected token '" + tok.text + "' at pos " + std::to_string(tok.pos));
    }

    const std::vector<Token>& tokens_;
    size_t pos_;
    const std::unordered_map<std::string, DimVec>& catalog_;
    const std::unordered_map<std::string, DimVec>* overrides_;
};

}  // namespace detail

inline VerificationResult verify_equation(
    const std::string& expr,
    const std::unordered_map<std::string, DimVec>* overrides = nullptr
) {
    try {
        detail::Lexer lexer(expr);
        const auto tokens = lexer.tokenize();
        detail::Parser parser(tokens, default_catalog(), overrides);
        return parser.parse_equation();
    } catch (const std::exception& ex) {
        return {false, DimVec::dimensionless(), false, ex.what()};
    }
}

}  // namespace si
}  // namespace orthog_physguard

#endif  // ORTHOG_PHYSGUARD_SI_DIMENSIONS_HPP
