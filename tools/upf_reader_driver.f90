! Standalone validation driver, not a substitute for any QE computation.
program upf_reader_oracle
  use, intrinsic :: iso_fortran_env, only: output_unit
  use pseudo_types, only: pseudo_upf
  use read_upf_new_module, only: read_upf_new
  use read_upf_v1_module, only: read_upf_v1
  use upf_dump, only: seed_upf,dump_upf
  implicit none
  type(pseudo_upf) :: upf
  character(len=4096) :: filename
  character(len=8) :: reader
  integer :: ierr
  call get_command_argument(1,filename)
  call get_command_argument(2,reader)
  call seed_upf(upf)
  if(trim(reader)=='v1')then
    call read_upf_v1(trim(filename),upf,ierr)
  else
    call read_upf_new(trim(filename),upf,ierr)
  endif
  write(output_unit,'(A)') '@@UPF_DUMP_BEGIN'
  call dump_upf(upf,ierr,trim(reader)=='v1')
  write(output_unit,'(A)') '@@UPF_DUMP_END'
end program
