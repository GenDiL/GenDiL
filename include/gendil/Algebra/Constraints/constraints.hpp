// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/** @file @brief Essential DoF sets, Dirichlet RHS lifting, and constrained linear actions. */

/// Immutable essential DoF ownership and borrowed execution views.
#include "gendil/Algebra/Constraints/essentialdofs.hpp"

/// @ref gendil::UpdateDirichletRhs constructs the constrained right-hand side.
#include "gendil/Algebra/Constraints/dirichletrhs.hpp"

/// @ref gendil::MakeDirichletOperator wraps an existing linear operator.
#include "gendil/Algebra/Constraints/dirichletoperator.hpp"
