! Validation-only dump; original reader modules remain unchanged.
module upf_dump
use pseudo_types
use iso_fortran_env,only:int64
use, intrinsic::ieee_arithmetic,only:ieee_is_nan
implicit none
contains
subroutine seed_upf(upf)
type(pseudo_upf),intent(inout)::upf
upf%generated=repeat(achar(34),80)
upf%author=repeat(achar(35),80)
upf%date=repeat(achar(36),80)
upf%comment=repeat(achar(37),80)
upf%psd=repeat(achar(38),2)
upf%typ=repeat(achar(39),4)
upf%rel=repeat(achar(40),6)
upf%tvanp=.true.
upf%tcoulombp=.false.
upf%nlcc=.true.
upf%is_gth=.false.
upf%is_multiproj=.true.
upf%with_metagga_info=.false.
upf%dft=repeat(achar(47),25)
upf%zp=15.0_DP / 8.0_DP
upf%etotps=16.0_DP / 8.0_DP
upf%ecutwfc=17.0_DP / 8.0_DP
upf%ecutrho=18.0_DP / 8.0_DP
upf%nv=repeat(achar(52),11)
upf%lmax=20
upf%lmax_rho=21
upf%nwfc=23
upf%nbeta=24
upf%kkbeta=26
upf%mesh=39
upf%xmin=40.0_DP / 8.0_DP
upf%rmax=41.0_DP / 8.0_DP
upf%zmesh=42.0_DP / 8.0_DP
upf%dx=43.0_DP / 8.0_DP
upf%lloc=47
upf%rcloc=48.0_DP / 8.0_DP
upf%q_with_l=.false.
upf%nqf=52
upf%nqlc=53
upf%qqq_eps=54.0_DP / 8.0_DP
upf%has_wfc=.true.
upf%has_so=.false.
upf%paw_data_format=70
upf%tpawp=.false.
upf%has_gipaw=.true.
upf%paw_as_gipaw=.false.
upf%gipaw_data_format=74
upf%gipaw_ncore_orbitals=75
upf%gipaw_wfs_nchannels=82
upf%md5_cksum=repeat(achar(122),32)
upf%paw%raug=98.0_DP / 8.0_DP
upf%paw%iraug=99
upf%paw%lmax_aug=100
upf%paw%core_energy=101.0_DP / 8.0_DP
upf%paw%augshape=repeat(achar(45),12)
call reset_upf(upf)
end subroutine
function policy(upf,name,ierr,legacy,skip_qfuncl,ncpp,psml,uspp_version) result(reason)
type(pseudo_upf),intent(in)::upf
character(*),intent(in)::name
integer,intent(in)::ierr
logical,intent(in)::legacy,skip_qfuncl,ncpp,psml
integer,intent(in)::uspp_version
character(:),allocatable::reason
reason=''
if(ierr/=0 .and. ierr/=-2)then
reason='error-output-policy'
return
endif
if(uspp_version>=0)then
if(name=='chi'.and.uspp_version>=10.and.uspp_version<60)then
reason='uspp-chi-unwritten'
return
endif
if(name=='rinner'.and.uspp_version>=10.and.uspp_version<51)then
reason='uspp-rinner-definedness-separate'
return
endif
if(name=='rab'.and.uspp_version>=10.and.uspp_version<20)then
reason='uspp-rab-definedness-separate'
return
endif
if(name=='lll'.and.uspp_version==0.and.upf%nbeta>upf%nwfc)then
reason='uspp-lll-definedness-separate'
return
endif
if(name=='qqq'.or.name=='rinner')return
endif
if(ncpp.and.name=='beta')then
reason='ncpp-beta-definedness-separate'
return
endif
if(ncpp)then
select case(name)
case('kbeta','dion','rcut','rcutus','els_beta')
return
end select
endif
if(psml.and.name=='oc')then
reason='psml-occupancy-definedness-separate'
return
endif
if(psml.and.name=='qqq')return
if(skip_qfuncl.and.name=='qfuncl')then
reason='internal-qfuncl-definedness-separate'
return
endif
if(upf%nbeta==0)then
select case(name)
case('kbeta','lll','beta','dion','rinner','qqq','qfunc','qfcoef','rcut','rcutus','els_beta')
reason='zero-projector-dummy-storage'
return
end select
endif
if(.not.legacy.and.name=='qqq'.and..not.upf%tvanp.and..not.upf%tpawp)then
reason='new-normconserving-qqq-unwritten'
return
endif
if(.not.legacy.and.name=='rinner'.and.ierr==0)then
reason='new-schema-rinner-unwritten'
return
endif
if(.not.legacy.and.name=='rinner'.and.upf%nqf<=0)then
reason='new-nqf-zero-rinner-unwritten'
return
endif
if(name=='vnl')then
reason='semilocal-unwritten-channels'
return
endif
end function
subroutine dump_upf(upf,ierr,legacy,skip_qfuncl,ncpp,psml,uspp_version)
type(pseudo_upf),intent(in)::upf
integer,intent(in)::ierr
logical,intent(in),optional::legacy,skip_qfuncl,ncpp,psml
integer,intent(in),optional::uspp_version
integer::uspp
logical::old,skip_q,oldnc,ispsml
integer::i,j
integer(int64),allocatable::bits(:)
real(DP),allocatable::reals(:)
character(:),allocatable::reason
old=.false.
if(present(legacy))old=legacy
skip_q=.false.
if(present(skip_qfuncl))skip_q=skip_qfuncl
oldnc=.false.
if(present(ncpp))oldnc=ncpp
ispsml=.false.
if(present(psml))ispsml=psml
uspp=-1
if(present(uspp_version))then
uspp=uspp_version
old=.true.
endif
write(*,'(a,i0)')'IERR ',ierr
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.generated SKIP error-output-policy"
else
write(*,'(a,80(z2.2))')"upf.generated ",(iachar(upf%generated(i:i)),i=1,80)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.author SKIP error-output-policy"
else
write(*,'(a,80(z2.2))')"upf.author ",(iachar(upf%author(i:i)),i=1,80)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.date SKIP error-output-policy"
else
write(*,'(a,80(z2.2))')"upf.date ",(iachar(upf%date(i:i)),i=1,80)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.comment SKIP error-output-policy"
else
write(*,'(a,80(z2.2))')"upf.comment ",(iachar(upf%comment(i:i)),i=1,80)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.psd SKIP error-output-policy"
else
write(*,'(a,2(z2.2))')"upf.psd ",(iachar(upf%psd(i:i)),i=1,2)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.typ SKIP error-output-policy"
else
write(*,'(a,4(z2.2))')"upf.typ ",(iachar(upf%typ(i:i)),i=1,4)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.rel SKIP error-output-policy"
else
write(*,'(a,6(z2.2))')"upf.rel ",(iachar(upf%rel(i:i)),i=1,6)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.tvanp SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.tvanp ",upf%tvanp
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.tcoulombp SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.tcoulombp ",upf%tcoulombp
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nlcc SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.nlcc ",upf%nlcc
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.is_gth SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.is_gth ",upf%is_gth
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.is_multiproj SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.is_multiproj ",upf%is_multiproj
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.with_metagga_info SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.with_metagga_info ",upf%with_metagga_info
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.dft SKIP error-output-policy"
else
write(*,'(a,25(z2.2))')"upf.dft ",(iachar(upf%dft(i:i)),i=1,25)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.zp SKIP error-output-policy"
else
if(ieee_is_nan(upf%zp))then
write(*,'(a)')"upf.zp NAN"
else
write(*,'(a,z16.16)')"upf.zp ",transfer(upf%zp,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.etotps SKIP error-output-policy"
else
if(ieee_is_nan(upf%etotps))then
write(*,'(a)')"upf.etotps NAN"
else
write(*,'(a,z16.16)')"upf.etotps ",transfer(upf%etotps,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.ecutwfc SKIP error-output-policy"
else
if(ieee_is_nan(upf%ecutwfc))then
write(*,'(a)')"upf.ecutwfc NAN"
else
write(*,'(a,z16.16)')"upf.ecutwfc ",transfer(upf%ecutwfc,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.ecutrho SKIP error-output-policy"
else
if(ieee_is_nan(upf%ecutrho))then
write(*,'(a)')"upf.ecutrho NAN"
else
write(*,'(a,z16.16)')"upf.ecutrho ",transfer(upf%ecutrho,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nv SKIP error-output-policy"
else
write(*,'(a,11(z2.2))')"upf.nv ",(iachar(upf%nv(i:i)),i=1,11)
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.lmax SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.lmax ",upf%lmax
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.lmax_rho SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.lmax_rho ",upf%lmax_rho
endif
if(allocated(upf%vnl))then
write(*,'(a)')"upf.vnl A"
do i=1,3
write(*,'(i0)')size(upf%vnl,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%vnl,i)
enddo
reason=policy(upf,"vnl",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%vnl,[size(upf%vnl)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.vnl U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nwfc SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.nwfc ",upf%nwfc
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nbeta SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.nbeta ",upf%nbeta
endif
if(allocated(upf%kbeta))then
write(*,'(a)')"upf.kbeta A"
do i=1,1
write(*,'(i0)')size(upf%kbeta,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%kbeta,i)
enddo
reason=policy(upf,"kbeta",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
if(size(upf%kbeta)>0)write(*,'(i0)')reshape(upf%kbeta,[size(upf%kbeta)])
endif
else
write(*,'(a)')"upf.kbeta U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.kkbeta SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.kkbeta ",upf%kkbeta
endif
if(allocated(upf%lll))then
write(*,'(a)')"upf.lll A"
do i=1,1
write(*,'(i0)')size(upf%lll,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%lll,i)
enddo
reason=policy(upf,"lll",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
if(size(upf%lll)>0)write(*,'(i0)')reshape(upf%lll,[size(upf%lll)])
endif
else
write(*,'(a)')"upf.lll U"
endif
if(allocated(upf%beta))then
write(*,'(a)')"upf.beta A"
do i=1,2
write(*,'(i0)')size(upf%beta,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%beta,i)
enddo
reason=policy(upf,"beta",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%beta,[size(upf%beta)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.beta U"
endif
if(allocated(upf%els))then
write(*,'(a)')"upf.els A"
do i=1,1
write(*,'(i0)')size(upf%els,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%els,i)
enddo
reason=policy(upf,"els",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
do i=lbound(upf%els,1),ubound(upf%els,1)
write(*,'(2(z2.2))')(iachar(upf%els(i)(j:j)),j=1,2)
enddo
endif
else
write(*,'(a)')"upf.els U"
endif
if(allocated(upf%els_beta))then
write(*,'(a)')"upf.els_beta A"
do i=1,1
write(*,'(i0)')size(upf%els_beta,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%els_beta,i)
enddo
reason=policy(upf,"els_beta",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
do i=lbound(upf%els_beta,1),ubound(upf%els_beta,1)
write(*,'(2(z2.2))')(iachar(upf%els_beta(i)(j:j)),j=1,2)
enddo
endif
else
write(*,'(a)')"upf.els_beta U"
endif
if(allocated(upf%nchi))then
write(*,'(a)')"upf.nchi A"
do i=1,1
write(*,'(i0)')size(upf%nchi,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%nchi,i)
enddo
reason=policy(upf,"nchi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
if(size(upf%nchi)>0)write(*,'(i0)')reshape(upf%nchi,[size(upf%nchi)])
endif
else
write(*,'(a)')"upf.nchi U"
endif
if(allocated(upf%lchi))then
write(*,'(a)')"upf.lchi A"
do i=1,1
write(*,'(i0)')size(upf%lchi,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%lchi,i)
enddo
reason=policy(upf,"lchi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
if(size(upf%lchi)>0)write(*,'(i0)')reshape(upf%lchi,[size(upf%lchi)])
endif
else
write(*,'(a)')"upf.lchi U"
endif
if(allocated(upf%oc))then
write(*,'(a)')"upf.oc A"
do i=1,1
write(*,'(i0)')size(upf%oc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%oc,i)
enddo
reason=policy(upf,"oc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%oc,[size(upf%oc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.oc U"
endif
if(allocated(upf%epseu))then
write(*,'(a)')"upf.epseu A"
do i=1,1
write(*,'(i0)')size(upf%epseu,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%epseu,i)
enddo
reason=policy(upf,"epseu",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%epseu,[size(upf%epseu)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.epseu U"
endif
if(allocated(upf%rcut_chi))then
write(*,'(a)')"upf.rcut_chi A"
do i=1,1
write(*,'(i0)')size(upf%rcut_chi,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rcut_chi,i)
enddo
reason=policy(upf,"rcut_chi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rcut_chi,[size(upf%rcut_chi)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rcut_chi U"
endif
if(allocated(upf%rcutus_chi))then
write(*,'(a)')"upf.rcutus_chi A"
do i=1,1
write(*,'(i0)')size(upf%rcutus_chi,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rcutus_chi,i)
enddo
reason=policy(upf,"rcutus_chi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rcutus_chi,[size(upf%rcutus_chi)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rcutus_chi U"
endif
if(allocated(upf%chi))then
write(*,'(a)')"upf.chi A"
do i=1,2
write(*,'(i0)')size(upf%chi,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%chi,i)
enddo
reason=policy(upf,"chi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%chi,[size(upf%chi)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.chi U"
endif
if(allocated(upf%rho_at))then
write(*,'(a)')"upf.rho_at A"
do i=1,1
write(*,'(i0)')size(upf%rho_at,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rho_at,i)
enddo
reason=policy(upf,"rho_at",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rho_at,[size(upf%rho_at)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rho_at U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.mesh SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.mesh ",upf%mesh
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.xmin SKIP error-output-policy"
else
if(ieee_is_nan(upf%xmin))then
write(*,'(a)')"upf.xmin NAN"
else
write(*,'(a,z16.16)')"upf.xmin ",transfer(upf%xmin,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.rmax SKIP error-output-policy"
else
if(ieee_is_nan(upf%rmax))then
write(*,'(a)')"upf.rmax NAN"
else
write(*,'(a,z16.16)')"upf.rmax ",transfer(upf%rmax,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.zmesh SKIP error-output-policy"
else
if(ieee_is_nan(upf%zmesh))then
write(*,'(a)')"upf.zmesh NAN"
else
write(*,'(a,z16.16)')"upf.zmesh ",transfer(upf%zmesh,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.dx SKIP error-output-policy"
else
if(ieee_is_nan(upf%dx))then
write(*,'(a)')"upf.dx NAN"
else
write(*,'(a,z16.16)')"upf.dx ",transfer(upf%dx,0_int64)
endif
endif
if(allocated(upf%r))then
write(*,'(a)')"upf.r A"
do i=1,1
write(*,'(i0)')size(upf%r,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%r,i)
enddo
reason=policy(upf,"r",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%r,[size(upf%r)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.r U"
endif
if(allocated(upf%rab))then
write(*,'(a)')"upf.rab A"
do i=1,1
write(*,'(i0)')size(upf%rab,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rab,i)
enddo
reason=policy(upf,"rab",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rab,[size(upf%rab)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rab U"
endif
if(allocated(upf%rho_atc))then
write(*,'(a)')"upf.rho_atc A"
do i=1,1
write(*,'(i0)')size(upf%rho_atc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rho_atc,i)
enddo
reason=policy(upf,"rho_atc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rho_atc,[size(upf%rho_atc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rho_atc U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.lloc SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.lloc ",upf%lloc
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.rcloc SKIP error-output-policy"
else
if(ieee_is_nan(upf%rcloc))then
write(*,'(a)')"upf.rcloc NAN"
else
write(*,'(a,z16.16)')"upf.rcloc ",transfer(upf%rcloc,0_int64)
endif
endif
if(allocated(upf%vloc))then
write(*,'(a)')"upf.vloc A"
do i=1,1
write(*,'(i0)')size(upf%vloc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%vloc,i)
enddo
reason=policy(upf,"vloc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%vloc,[size(upf%vloc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.vloc U"
endif
if(allocated(upf%dion))then
write(*,'(a)')"upf.dion A"
do i=1,2
write(*,'(i0)')size(upf%dion,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%dion,i)
enddo
reason=policy(upf,"dion",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%dion,[size(upf%dion)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.dion U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.q_with_l SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.q_with_l ",upf%q_with_l
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nqf SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.nqf ",upf%nqf
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.nqlc SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.nqlc ",upf%nqlc
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.qqq_eps SKIP error-output-policy"
else
if(ieee_is_nan(upf%qqq_eps))then
write(*,'(a)')"upf.qqq_eps NAN"
else
write(*,'(a,z16.16)')"upf.qqq_eps ",transfer(upf%qqq_eps,0_int64)
endif
endif
if(allocated(upf%rinner))then
write(*,'(a)')"upf.rinner A"
do i=1,1
write(*,'(i0)')size(upf%rinner,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rinner,i)
enddo
reason=policy(upf,"rinner",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rinner,[size(upf%rinner)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rinner U"
endif
if(allocated(upf%qqq))then
write(*,'(a)')"upf.qqq A"
do i=1,2
write(*,'(i0)')size(upf%qqq,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%qqq,i)
enddo
reason=policy(upf,"qqq",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%qqq,[size(upf%qqq)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.qqq U"
endif
if(allocated(upf%qfunc))then
write(*,'(a)')"upf.qfunc A"
do i=1,2
write(*,'(i0)')size(upf%qfunc,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%qfunc,i)
enddo
reason=policy(upf,"qfunc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%qfunc,[size(upf%qfunc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.qfunc U"
endif
if(allocated(upf%qfuncl))then
write(*,'(a)')"upf.qfuncl A"
do i=1,3
write(*,'(i0)')size(upf%qfuncl,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%qfuncl,i)
enddo
reason=policy(upf,"qfuncl",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%qfuncl,[size(upf%qfuncl)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.qfuncl U"
endif
if(allocated(upf%qfcoef))then
write(*,'(a)')"upf.qfcoef A"
do i=1,4
write(*,'(i0)')size(upf%qfcoef,i)
enddo
do i=1,4
write(*,'(i0)')lbound(upf%qfcoef,i)
enddo
reason=policy(upf,"qfcoef",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%qfcoef,[size(upf%qfcoef)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.qfcoef U"
endif
if(allocated(upf%tau_core))then
write(*,'(a)')"upf.tau_core A"
do i=1,1
write(*,'(i0)')size(upf%tau_core,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%tau_core,i)
enddo
reason=policy(upf,"tau_core",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%tau_core,[size(upf%tau_core)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.tau_core U"
endif
if(allocated(upf%tau_atom))then
write(*,'(a)')"upf.tau_atom A"
do i=1,1
write(*,'(i0)')size(upf%tau_atom,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%tau_atom,i)
enddo
reason=policy(upf,"tau_atom",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%tau_atom,[size(upf%tau_atom)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.tau_atom U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.has_wfc SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.has_wfc ",upf%has_wfc
endif
if(allocated(upf%aewfc))then
write(*,'(a)')"upf.aewfc A"
do i=1,2
write(*,'(i0)')size(upf%aewfc,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%aewfc,i)
enddo
reason=policy(upf,"aewfc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%aewfc,[size(upf%aewfc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.aewfc U"
endif
if(allocated(upf%pswfc))then
write(*,'(a)')"upf.pswfc A"
do i=1,2
write(*,'(i0)')size(upf%pswfc,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%pswfc,i)
enddo
reason=policy(upf,"pswfc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%pswfc,[size(upf%pswfc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.pswfc U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.has_so SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.has_so ",upf%has_so
endif
if(allocated(upf%rcut))then
write(*,'(a)')"upf.rcut A"
do i=1,1
write(*,'(i0)')size(upf%rcut,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rcut,i)
enddo
reason=policy(upf,"rcut",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rcut,[size(upf%rcut)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rcut U"
endif
if(allocated(upf%rcutus))then
write(*,'(a)')"upf.rcutus A"
do i=1,1
write(*,'(i0)')size(upf%rcutus,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%rcutus,i)
enddo
reason=policy(upf,"rcutus",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%rcutus,[size(upf%rcutus)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.rcutus U"
endif
if(allocated(upf%jchi))then
write(*,'(a)')"upf.jchi A"
do i=1,1
write(*,'(i0)')size(upf%jchi,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%jchi,i)
enddo
reason=policy(upf,"jchi",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%jchi,[size(upf%jchi)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.jchi U"
endif
if(allocated(upf%jjj))then
write(*,'(a)')"upf.jjj A"
do i=1,1
write(*,'(i0)')size(upf%jjj,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%jjj,i)
enddo
reason=policy(upf,"jjj",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%jjj,[size(upf%jjj)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.jjj U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw_data_format SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.paw_data_format ",upf%paw_data_format
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.tpawp SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.tpawp ",upf%tpawp
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.has_gipaw SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.has_gipaw ",upf%has_gipaw
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw_as_gipaw SKIP error-output-policy"
else
write(*,'(a,l1)')"upf.paw_as_gipaw ",upf%paw_as_gipaw
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.gipaw_data_format SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.gipaw_data_format ",upf%gipaw_data_format
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.gipaw_ncore_orbitals SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.gipaw_ncore_orbitals ",upf%gipaw_ncore_orbitals
endif
if(allocated(upf%gipaw_core_orbital_n))then
write(*,'(a)')"upf.gipaw_core_orbital_n A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_core_orbital_n,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_core_orbital_n,i)
enddo
reason=policy(upf,"gipaw_core_orbital_n",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_core_orbital_n,[size(upf%gipaw_core_orbital_n)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_core_orbital_n U"
endif
if(allocated(upf%gipaw_core_orbital_l))then
write(*,'(a)')"upf.gipaw_core_orbital_l A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_core_orbital_l,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_core_orbital_l,i)
enddo
reason=policy(upf,"gipaw_core_orbital_l",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_core_orbital_l,[size(upf%gipaw_core_orbital_l)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_core_orbital_l U"
endif
if(allocated(upf%gipaw_core_orbital_el))then
write(*,'(a)')"upf.gipaw_core_orbital_el A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_core_orbital_el,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_core_orbital_el,i)
enddo
reason=policy(upf,"gipaw_core_orbital_el",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
do i=lbound(upf%gipaw_core_orbital_el,1),ubound(upf%gipaw_core_orbital_el,1)
write(*,'(2(z2.2))')(iachar(upf%gipaw_core_orbital_el(i)(j:j)),j=1,2)
enddo
endif
else
write(*,'(a)')"upf.gipaw_core_orbital_el U"
endif
if(allocated(upf%gipaw_core_orbital))then
write(*,'(a)')"upf.gipaw_core_orbital A"
do i=1,2
write(*,'(i0)')size(upf%gipaw_core_orbital,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%gipaw_core_orbital,i)
enddo
reason=policy(upf,"gipaw_core_orbital",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_core_orbital,[size(upf%gipaw_core_orbital)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_core_orbital U"
endif
if(allocated(upf%gipaw_vlocal_ae))then
write(*,'(a)')"upf.gipaw_vlocal_ae A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_vlocal_ae,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_vlocal_ae,i)
enddo
reason=policy(upf,"gipaw_vlocal_ae",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_vlocal_ae,[size(upf%gipaw_vlocal_ae)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_vlocal_ae U"
endif
if(allocated(upf%gipaw_vlocal_ps))then
write(*,'(a)')"upf.gipaw_vlocal_ps A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_vlocal_ps,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_vlocal_ps,i)
enddo
reason=policy(upf,"gipaw_vlocal_ps",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_vlocal_ps,[size(upf%gipaw_vlocal_ps)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_vlocal_ps U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.gipaw_wfs_nchannels SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.gipaw_wfs_nchannels ",upf%gipaw_wfs_nchannels
endif
if(allocated(upf%gipaw_wfs_el))then
write(*,'(a)')"upf.gipaw_wfs_el A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_wfs_el,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_wfs_el,i)
enddo
reason=policy(upf,"gipaw_wfs_el",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
do i=lbound(upf%gipaw_wfs_el,1),ubound(upf%gipaw_wfs_el,1)
write(*,'(2(z2.2))')(iachar(upf%gipaw_wfs_el(i)(j:j)),j=1,2)
enddo
endif
else
write(*,'(a)')"upf.gipaw_wfs_el U"
endif
if(allocated(upf%gipaw_wfs_ll))then
write(*,'(a)')"upf.gipaw_wfs_ll A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_wfs_ll,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_wfs_ll,i)
enddo
reason=policy(upf,"gipaw_wfs_ll",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
if(size(upf%gipaw_wfs_ll)>0)write(*,'(i0)')reshape(upf%gipaw_wfs_ll,[size(upf%gipaw_wfs_ll)])
endif
else
write(*,'(a)')"upf.gipaw_wfs_ll U"
endif
if(allocated(upf%gipaw_wfs_ae))then
write(*,'(a)')"upf.gipaw_wfs_ae A"
do i=1,2
write(*,'(i0)')size(upf%gipaw_wfs_ae,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%gipaw_wfs_ae,i)
enddo
reason=policy(upf,"gipaw_wfs_ae",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_wfs_ae,[size(upf%gipaw_wfs_ae)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_wfs_ae U"
endif
if(allocated(upf%gipaw_wfs_rcut))then
write(*,'(a)')"upf.gipaw_wfs_rcut A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_wfs_rcut,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_wfs_rcut,i)
enddo
reason=policy(upf,"gipaw_wfs_rcut",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_wfs_rcut,[size(upf%gipaw_wfs_rcut)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_wfs_rcut U"
endif
if(allocated(upf%gipaw_wfs_rcutus))then
write(*,'(a)')"upf.gipaw_wfs_rcutus A"
do i=1,1
write(*,'(i0)')size(upf%gipaw_wfs_rcutus,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%gipaw_wfs_rcutus,i)
enddo
reason=policy(upf,"gipaw_wfs_rcutus",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_wfs_rcutus,[size(upf%gipaw_wfs_rcutus)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_wfs_rcutus U"
endif
if(allocated(upf%gipaw_wfs_ps))then
write(*,'(a)')"upf.gipaw_wfs_ps A"
do i=1,2
write(*,'(i0)')size(upf%gipaw_wfs_ps,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%gipaw_wfs_ps,i)
enddo
reason=policy(upf,"gipaw_wfs_ps",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%gipaw_wfs_ps,[size(upf%gipaw_wfs_ps)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.gipaw_wfs_ps U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.md5_cksum SKIP error-output-policy"
else
write(*,'(a,32(z2.2))')"upf.md5_cksum ",(iachar(upf%md5_cksum(i:i)),i=1,32)
endif
if(allocated(upf%paw%ae_rho_atc))then
write(*,'(a)')"upf.paw.ae_rho_atc A"
do i=1,1
write(*,'(i0)')size(upf%paw%ae_rho_atc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%paw%ae_rho_atc,i)
enddo
reason=policy(upf,"ae_rho_atc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%ae_rho_atc,[size(upf%paw%ae_rho_atc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.ae_rho_atc U"
endif
if(allocated(upf%paw%pfunc))then
write(*,'(a)')"upf.paw.pfunc A"
do i=1,3
write(*,'(i0)')size(upf%paw%pfunc,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%paw%pfunc,i)
enddo
reason=policy(upf,"pfunc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%pfunc,[size(upf%paw%pfunc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.pfunc U"
endif
if(allocated(upf%paw%pfunc_rel))then
write(*,'(a)')"upf.paw.pfunc_rel A"
do i=1,3
write(*,'(i0)')size(upf%paw%pfunc_rel,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%paw%pfunc_rel,i)
enddo
reason=policy(upf,"pfunc_rel",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%pfunc_rel,[size(upf%paw%pfunc_rel)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.pfunc_rel U"
endif
if(allocated(upf%paw%ptfunc))then
write(*,'(a)')"upf.paw.ptfunc A"
do i=1,3
write(*,'(i0)')size(upf%paw%ptfunc,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%paw%ptfunc,i)
enddo
reason=policy(upf,"ptfunc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%ptfunc,[size(upf%paw%ptfunc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.ptfunc U"
endif
if(allocated(upf%paw%aewfc_rel))then
write(*,'(a)')"upf.paw.aewfc_rel A"
do i=1,2
write(*,'(i0)')size(upf%paw%aewfc_rel,i)
enddo
do i=1,2
write(*,'(i0)')lbound(upf%paw%aewfc_rel,i)
enddo
reason=policy(upf,"aewfc_rel",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%aewfc_rel,[size(upf%paw%aewfc_rel)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.aewfc_rel U"
endif
if(allocated(upf%paw%ae_vloc))then
write(*,'(a)')"upf.paw.ae_vloc A"
do i=1,1
write(*,'(i0)')size(upf%paw%ae_vloc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%paw%ae_vloc,i)
enddo
reason=policy(upf,"ae_vloc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%ae_vloc,[size(upf%paw%ae_vloc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.ae_vloc U"
endif
if(allocated(upf%paw%oc))then
write(*,'(a)')"upf.paw.oc A"
do i=1,1
write(*,'(i0)')size(upf%paw%oc,i)
enddo
do i=1,1
write(*,'(i0)')lbound(upf%paw%oc,i)
enddo
reason=policy(upf,"oc",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%oc,[size(upf%paw%oc)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.oc U"
endif
if(allocated(upf%paw%augmom))then
write(*,'(a)')"upf.paw.augmom A"
do i=1,3
write(*,'(i0)')size(upf%paw%augmom,i)
enddo
do i=1,3
write(*,'(i0)')lbound(upf%paw%augmom,i)
enddo
reason=policy(upf,"augmom",ierr,old,skip_q,oldnc,ispsml,uspp)
if(len(reason)>0)then
write(*,'(a)')'SKIP '//reason
else
reals=reshape(upf%paw%augmom,[size(upf%paw%augmom)])
do i=1,size(reals)
if(ieee_is_nan(reals(i)))then
write(*,'(a)')'NAN'
else
write(*,'(z16.16)')transfer(reals(i),0_int64)
endif
enddo
endif
else
write(*,'(a)')"upf.paw.augmom U"
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw.raug SKIP error-output-policy"
else
if(ieee_is_nan(upf%paw%raug))then
write(*,'(a)')"upf.paw.raug NAN"
else
write(*,'(a,z16.16)')"upf.paw.raug ",transfer(upf%paw%raug,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw.iraug SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.paw.iraug ",upf%paw%iraug
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw.lmax_aug SKIP error-output-policy"
else
write(*,'(a,i0)')"upf.paw.lmax_aug ",upf%paw%lmax_aug
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw.core_energy SKIP error-output-policy"
else
if(ieee_is_nan(upf%paw%core_energy))then
write(*,'(a)')"upf.paw.core_energy NAN"
else
write(*,'(a,z16.16)')"upf.paw.core_energy ",transfer(upf%paw%core_energy,0_int64)
endif
endif
if(ierr/=0.and.(old.or.ierr/=-2))then
write(*,'(a)')"upf.paw.augshape SKIP error-output-policy"
else
write(*,'(a,12(z2.2))')"upf.paw.augshape ",(iachar(upf%paw%augshape(i:i)),i=1,12)
endif
end subroutine
end module
