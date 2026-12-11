! ICON4Py - ICON inspired code in Python and GT4Py
!
! Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
! All rights reserved.
!
! Please, refer to the LICENSE file in the root directory.
! SPDX-License-Identifier: BSD-3-Clause

program call_prestart
   use, intrinsic :: iso_c_binding
   use square_plugin
   implicit none
   integer(c_int) :: rc
   real(c_double), dimension(:, :), allocatable :: input, result

   allocate (input(4, 3), result(4, 3))
   input = 3.0d0
   result = 0.0d0

#ifndef SKIP_PRESTART
   call square_plugin_prestart(rc)
   if (rc /= 1) then
      print *, "prestart failed with rc = ", rc
      call exit(1)
   end if
#endif
#ifdef EXPECT_INIT_FAILURE
   call square_plugin_prestart_join(rc)
   if (rc /= 2) call exit(1)
   call square_from_function(input, result, rc)
   if (rc /= 2) call exit(1)
   print *, "passed"
   call exit(0)
#endif
#ifndef SKIP_JOIN
   call square_plugin_prestart_join(rc)
   if (rc /= 1) then
      print *, "prestart_join failed with rc = ", rc
      call exit(1)
   end if
#endif

   call square_from_function(input, result, rc)
   if (rc /= 1) then
      print *, "square_from_function failed with rc = ", rc
      call exit(1)
   end if

   if (all(result == 9.0d0)) then
      print *, "passed"
   else
      print *, "failed"
      call exit(1)
   end if
end program call_prestart
