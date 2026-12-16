// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/** @file @brief Internal reusable vector storage for strong Dirichlet actions. */

#include "gendil/Algebra/Constraints/essentialdofs.hpp"
#include "gendil/Algebra/Vector/operations.hpp"
#include "gendil/Algebra/vectormapconcept.hpp"
#include <type_traits>

namespace gendil::dirichlet_operator_detail {

/// Select homogeneous projection without supplying a prescribed-value vector.
struct HomogeneousValues {};

/// Validate the common algebraic numbering before allocating or writing vectors.
template<class Operator>
GlobalIndex ValidateExtent(const EssentialDofs& essential, const Operator& op)
{
   const auto n = essential.NumDofs();
   GENDIL_VERIFY(GetInputSize(op) == n && GetOutputSize(op) == n,
      "Dirichlet operators require a square operator matching the essential DoF extent.");
   return n;
}

/// Value supplied to the original operator at a constrained input coordinate.
GENDIL_HOST_DEVICE inline Real PrescribedValue(HomogeneousValues, GlobalIndex)
{
   return Real{0};
}

template<class Values>
GENDIL_HOST_DEVICE Real PrescribedValue(const Values& values, GlobalIndex i)
{
   return values[i];
}

/// Build the input seen by the original map, without reading free prescribed values.
template<class Source, class Values, class Destination>
struct ProjectInput
{
   EssentialDofsView dofs;
   Source source;
   Values values;
   Destination destination;

   GENDIL_HOST_DEVICE void operator()(GlobalIndex i)
   {
      destination[i] = dofs.Contains(i) ? PrescribedValue(values, i) : source[i];
   }
};

/// Deliver each global equation once, optionally preserving the existing output.
template<bool Add, bool AllConstrained, class Source, class Values,
   class Action, class Destination>
struct DeliverAction
{
   EssentialDofsView dofs;
   Source source;
   Values values;
   Action action;
   Destination destination;

   GENDIL_HOST_DEVICE void operator()(GlobalIndex i)
   {
      Real value;
      if constexpr (AllConstrained)
      {
         value = source[i] - PrescribedValue(values, i);
      }
      else
      {
         value = dofs.Contains(i) ? source[i] - PrescribedValue(values, i) : action[i];
      }
      if constexpr (Add) { destination[i] += value; }
      else { destination[i] = value; }
   }
};

/**
 * @brief Reuse projected-input and original-action vectors across applications.
 *
 * @c Run receives a complete operator, its essential set, and input/output
 * vectors. It delivers free rows of the original action and one constraint
 * equation per essential algebraic DoF. @c HomogeneousValues selects the linear
 * action; a prescribed vector selects residual substitution. Neither path
 * changes the original operator's storage or its restriction maps.
 */
class Workspace
{
   Vector projected_, action_;

   template<bool Add, bool OnDevice, class Output>
   static auto OutputData(Output& output)
   {
      if constexpr (Add) { return ReadWriteKernelVector<OnDevice>(output); }
      else { return WriteKernelVector<OnDevice>(output); }
   }

   template<bool OnDevice, bool Add, class Operator, class Input,
      class Values, class Output>
   void ApplyConstrained(
      const EssentialDofsView& dofs,
      const Operator& op,
      const Input& input,
      const Values& values,
      Output& output)
   {
      const auto n = dofs.NumDofs();
      const auto source = ReadKernelVector<OnDevice>(input);
      if (dofs.Size() == n)
      {
         auto destination = OutputData<Add, OnDevice>(output);
         KernelLoop<OnDevice>(n,
            DeliverAction<Add, true, decltype(source), Values,
               HomogeneousValues, decltype(destination)>{
                  dofs, source, values, {}, destination});
         return;
      }

      auto projected = WriteKernelVector<OnDevice>(projected_);
      KernelLoop<OnDevice>(n, ProjectInput{dofs, source, values, projected});
      Apply(op, projected_, action_);
      const auto action = ReadKernelVector<OnDevice>(action_);
      auto destination = OutputData<Add, OnDevice>(output);
      KernelLoop<OnDevice>(n,
         DeliverAction<Add, false, decltype(source), Values,
            decltype(action), decltype(destination)>{dofs, source, values, action, destination});
   }

public:
   explicit Workspace(GlobalIndex n) : projected_(n), action_(n) {}

   template<bool OnDevice, bool Add, class Operator, class Input,
      class Prescribed, class Output>
   void Run(
      const EssentialDofs& essential,
      const Operator& op,
      const Input& input,
      const Prescribed& prescribed,
      Output& output)
   {
      const auto n = ValidateExtent(essential, op);
      GENDIL_VERIFY(GetVectorSize(projected_) == n,
         "Dirichlet operator extents must remain fixed after construction.");
      GENDIL_VERIFY(GetVectorSize(input) == n && GetVectorSize(output) == n,
         "Dirichlet operator vectors must match the essential DoF extent.");
      if constexpr (!std::is_same_v<Prescribed, HomogeneousValues>)
      {
         GENDIL_VERIFY(GetVectorSize(prescribed) == n,
            "Dirichlet prescribed values must match the essential DoF extent.");
      }
      if (n == 0)
      {
         (void)WriteKernelVector<OnDevice>(output);
         return;
      }
      if (essential.Size() == 0)
      {
         // Keep the original operator's vector requirements independent of the
         // caller's storage type. No prescribed values are acquired or read.
         CopyVector<OnDevice>(input, projected_);
         Apply(op, projected_, action_);
         if constexpr (Add) { Axpy<OnDevice>(Real{1}, action_, output); }
         else { CopyVector<OnDevice>(action_, output); }
      }
      else
      {
         const auto dofs = GetKernelReadView<OnDevice>(essential);
         if constexpr (std::is_same_v<Prescribed, HomogeneousValues>)
         {
            ApplyConstrained<OnDevice, Add>(dofs, op, input, prescribed, output);
         }
         else
         {
            const auto values = ReadKernelVector<OnDevice>(prescribed);
            ApplyConstrained<OnDevice, Add>(dofs, op, input, values, output);
         }
      }
      if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   }
};

} // namespace gendil::dirichlet_operator_detail
