// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#ifdef GENDIL_USE_HYPRE

#include "gendil/Algebra/linearmaptraits.hpp"
#include "gendil/Algebra/SparseMatrixTypes/CSR/csrmatrixview.hpp"
#include "gendil/Interfaces/Hypre/hypreparcsrview.hpp"
#include "gendil/Interfaces/Hypre/hypretypes.hpp"
#include "gendil/Utilities/dependentfalse.hpp"

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace gendil
{

/**
 * @brief Serial Hypre ParCSR metadata carried alongside GenDiL-owned CSR data.
 *
 * `HypreCSRMatrix` owns ordinary GenDiL CSR storage, but its lazy
 * `HYPRE_ParCSRMatrix` shell still needs the global dimensions, partition
 * arrays, and communicator expected by Hypre. In the v1 interface these values
 * describe a rank-1, host-memory matrix on `hypre_MPI_COMM_SELF`: local rows and
 * columns are the full global matrix, and the two-entry start arrays are
 * `[0, global_size]`.
 *
 * The diagonal fields are GenDiL-side bookkeeping produced by
 * `FinalizeRawCOOToHypreCSR`. They let matvec-oriented code accept rectangular
 * or missing-diagonal matrices while allowing future solver wrappers to reject
 * matrices that are not suitable for Hypre preconditioners/solvers.
 */
struct HypreCSRMetadata
{
   /// Global row count passed to `HYPRE_ParCSRMatrixCreate`.
   HYPRE_BigInt global_num_rows = 0;

   /// Global column count passed to `HYPRE_ParCSRMatrixCreate`.
   HYPRE_BigInt global_num_cols = 0;

   /// Row ownership range for this rank; serial v1 uses `{0, global_num_rows}`.
   HYPRE_BigInt row_starts[2] = { 0, 0 };

   /// Column ownership range for this rank; serial v1 uses `{0, global_num_cols}`.
   HYPRE_BigInt col_starts[2] = { 0, 0 };

   /// Communicator associated with the Hypre shell; v1 uses `hypre_MPI_COMM_SELF`.
   MPI_Comm comm = hypre_MPI_COMM_SELF;

   /// True when the local/global matrix dimensions are square.
   bool is_square = false;

   /// True when every eligible diagonal row has an explicit diagonal entry.
   bool has_explicit_diagonal = false;

   /// Number of rows that can have a diagonal entry, `min(num_rows, num_cols)`.
   HYPRE_Int diagonal_rows = 0;

   /// Count of eligible rows where an explicit diagonal entry was found.
   HYPRE_Int explicit_diagonal_count = 0;

   /// Count of eligible rows where no explicit diagonal entry was found.
   HYPRE_Int missing_diagonal_count = 0;

   /// First eligible row missing an explicit diagonal, or `-1` when none is missing.
   HYPRE_Int first_missing_diagonal = -1;
};

template <
   typename Backend =
#ifdef GENDIL_USE_HYPRE_DEVICE
      HypreCSRDeviceBackend
#else
      HypreCSRHostBackend
#endif
   >
struct HypreCSRMatrix
{
   using value_type = HYPRE_Complex;
   using index_type = HYPRE_Int;
   using backend_type = Backend;
   using csr_type = CSRMatrix< HYPRE_Complex, HYPRE_Int, HostCSRBackend<> >;

   csr_type csr;
   HypreCSRMetadata metadata;
   backend_type backend{};
   mutable HYPRE_ParCSRMatrix host_parcsr = nullptr;
   mutable HYPRE_ParCSRMatrix device_parcsr = nullptr;

   HypreCSRMatrix() = default;

   HypreCSRMatrix(
      csr_type && csr_,
      HypreCSRMetadata metadata_,
      Backend backend_ = Backend{} )
   : csr( std::move( csr_ ) ),
     metadata( metadata_ ),
     backend( std::move( backend_ ) )
   { }

   HypreCSRMatrix( const HypreCSRMatrix & ) = delete;
   HypreCSRMatrix & operator=( const HypreCSRMatrix & ) = delete;

   HypreCSRMatrix( HypreCSRMatrix && other ) noexcept
   : csr( std::move( other.csr ) ),
     metadata( other.metadata ),
     backend( std::move( other.backend ) ),
     host_parcsr( other.host_parcsr ),
     device_parcsr( other.device_parcsr )
   {
      other.host_parcsr = nullptr;
      other.device_parcsr = nullptr;
   }

   HypreCSRMatrix & operator=( HypreCSRMatrix && other ) noexcept
   {
      if ( this != &other )
      {
         details::DestroyHypreParCSRView( host_parcsr );
         details::DestroyHypreParCSRView( device_parcsr );
         ResetState( backend );

         csr = std::move( other.csr );
         metadata = other.metadata;
         backend = std::move( other.backend );
         host_parcsr = other.host_parcsr;
         device_parcsr = other.device_parcsr;
         other.host_parcsr = nullptr;
         other.device_parcsr = nullptr;
      }
      return *this;
   }

   ~HypreCSRMatrix()
   {
      details::DestroyHypreParCSRView( host_parcsr );
      details::DestroyHypreParCSRView( device_parcsr );
      ResetState( backend );
   }

   template < typename InputVector, typename OutputVector >
   void operator()( const InputVector & x, OutputVector & y ) const
      requires requires
      {
         { Apply( backend, *this, x, y ) } -> std::same_as< void >;
      }
   {
      Apply( backend, *this, x, y );
   }

   HYPRE_ParCSRMatrix GetHostHypreParCSR() const
   {
      const auto csr_view = GetHostReadView( csr );
      if ( host_parcsr == nullptr )
      {
         host_parcsr =
            details::CreateHostHypreParCSRView( *this, csr_view );
      }
      return host_parcsr;
   }

   HYPRE_ParCSRMatrix GetDeviceHypreParCSR() const
   {
#ifdef GENDIL_USE_HYPRE_DEVICE
      const auto csr_view = GetDeviceReadView( csr );
      if ( device_parcsr == nullptr )
      {
         device_parcsr =
            details::CreateDeviceHypreParCSRView( *this, csr_view );
      }
      return device_parcsr;
#else
      static_assert(
         dependent_false_v< Backend >,
         "HypreCSRDeviceBackend requires GENDIL_USE_HYPRE_DEVICE. Configure GenDiL with CUDA/HIP and a matching device-enabled Hypre." );
      return nullptr;
#endif
   }

   HYPRE_ParCSRMatrix GetHypreParCSR() const
   {
      if constexpr ( is_host_matvec_backend_v< Backend > )
      {
         return GetHostHypreParCSR();
      }
      else if constexpr ( is_device_matvec_backend_v< Backend > )
      {
         return GetDeviceHypreParCSR();
      }
      else
      {
         static_assert(
            dependent_false_v< Backend >,
            "HypreCSRMatrix default Hypre view dispatch requires a backend inheriting HostMatVecBackend or DeviceMatVecBackend." );
      }
   }

   explicit operator HYPRE_ParCSRMatrix() const
   {
      return GetHypreParCSR();
   }
};

/// Semantic linearity is independent of vector storage and application support.
template<class Backend>
struct linear_map_traits<HypreCSRMatrix<Backend>> : std::true_type {};

/** Return the local input-vector extent of a process-local Hypre CSR map. */
template < typename Backend >
std::size_t GetInputSize(const HypreCSRMatrix< Backend > & matrix)
{
   GENDIL_VERIFY(
      matrix.csr.num_cols >= 0,
      "HypreCSRMatrix input extent must be nonnegative." );
   return static_cast< std::size_t >( matrix.csr.num_cols );
}

/** Return the local output-vector extent of a process-local Hypre CSR map. */
template < typename Backend >
std::size_t GetOutputSize(const HypreCSRMatrix< Backend > & matrix)
{
   GENDIL_VERIFY(
      matrix.csr.num_rows >= 0,
      "HypreCSRMatrix output extent must be nonnegative." );
   return static_cast< std::size_t >( matrix.csr.num_rows );
}

} // namespace gendil

#endif // GENDIL_USE_HYPRE
