#!/usr/bin/env python3
"""Independent pinned QE UPF reader differential validation.

Numeric acceptance is fixed before reading inputs: exact binary64 bits for
non-NaNs and NaN classification; statuses, shapes, bounds, fixed characters and
all other dump text are exact. Oracle dumps only read source-defined fields.
Explicit SKIP policies are reported separately from actual data comparisons.
All original modules, including the optional schema writer, compile unchanged.
"""

from collections import Counter
from functools import partial
import json
from pathlib import Path
import platform
import re
import shutil
import tempfile

import oracle as harness
from oracle import PROJECT as repo, build_rust, is_nan_bits, run, sha


SOURCE_FILES = tuple("upflib/" + name + ".f90" for name in (
    "upf_kinds", "upf_io", "upf_parallel_include", "pseudo_types", "upf_utils",
    "xmltools", "read_upf_new", "read_upf_v1", "write_upf_new", "upf_error",
))
INCLUDE_FILES = ("include/qe_version.h",)
FIXTURES = (
    ("C.UPF", "pseudo/C.UPF", "45b05499661f86ef1cefc89b0590294e89a0beb4", "v1 NC"),
    ("Rh.pbe-rrkjus_lb.UPF", "pseudo/Rh.pbe-rrkjus_lb.UPF", "a05bc6ec2cadfff4978b7eebaaefea7d61f45429", "v1 US"),
    ("Ar_ONCV_PBE-1.0.upf", "QEHeat/examples/pseudo/Ar_ONCV_PBE-1.0.upf", "4a97a350d3f24766b2987919d0b7cdefd868c031", "v2 NC"),
    ("Au.pz-rrkjus_aewfc.UPF", "pseudo/Au.pz-rrkjus_aewfc.UPF", "0a139353bb9aea792cd65ee3194b73c407aad922", "v2 US full-wavefunction"),
    ("As.pbe-n-kjpaw_psl.0.2.upf", "PP/simple_transport/examples/scf/As.pbe-n-kjpaw_psl.0.2.upf", "4c28e05c15bf2446bdd132e1432665257e384924", "v2 PAW NLCC GIPAW"),
    ("Au_ONCV_PBE_FR_.upf", "pseudo/Au_ONCV_PBE_FR_.upf", "b4e6a80ade5ab78d37a0850466b89faf03a842a8", "v2 NC spin-orbit"),
)
# The standard makes the items of the failed READ undefined; the original relies on processors that
# leave them, and the Rust reader keeps them.
V1_REASON = ("The BETA sections have no cutoff radii: the READ fails, ERR=200 continues and the test of "
             "RCUTUS uses the zeros assigned before.")
RUST_FILES = (
    "src/upf/read_new.rs", "src/upf/xml.rs", "src/upf/types.rs", "src/upf/utils.rs",
    "src/upf/read_v1.rs", "src/bin/upf_v1_probe.rs",
    "src/fortran/mod.rs", "src/fortran/array.rs", "src/fortran/chars.rs", "src/fortran/list_read.rs",
    "src/bin/upf_probe.rs", "tools/upf_dump.rs", "tools/upf_dump.f90",
    "tools/upf_reader_driver.f90", "tools/validate_upf.py", "tests/read_upf_new.rs",
    "src/upf/mod.rs", "src/lib.rs", "Cargo.toml", "Cargo.lock",
)
WRITER_DRIVER = """program schema_fixture_writer
  use pseudo_types,only:pseudo_upf
  use read_upf_new_module,only:read_upf_new
  use write_upf_new,only:write_upf
  use upf_dump,only:seed_upf
  implicit none
  type(pseudo_upf)::upf
  character(len=4096)::source,destination
  integer::ierr
  call get_command_argument(1,source)
  call get_command_argument(2,destination)
  call seed_upf(upf)
  call read_upf_new(trim(source),upf,ierr)
  if(ierr/=-2)error stop 'Writer input must be valid v2'
  call write_upf(trim(destination),upf,schema='qe_pp')
end program
"""


def tag(name, values, attrs=""):
    return f"<{name}{' ' + attrs if attrs else ''}>\n{values}\n</{name}>\n"


def small_fixture(extra_header="", extra_sections="", *, local=True):
    text = '<UPF version="2.0.1">\n<PP_HEADER element="He" pseudo_type="NC" z_valence="2.0D0" mesh_size="4" number_of_wfc="0" number_of_proj="0" ' + extra_header + '/>\n'
    text += '<PP_MESH mesh="4">\n' + tag('PP_R', '0.0 0.1 0.2 0.3') + tag('PP_RAB', '4*0.1') + '</PP_MESH>\n'
    if local:
        text += tag('PP_LOCAL', '-4.0 -3.0 -2.0 -1.0')
    text += '<PP_PSWFC>\n</PP_PSWFC>\n' + tag('PP_RHOATOM', '0.0 1.0 2.0 3.0')
    return (text + extra_sections + '</UPF>\n').encode('ascii')


def projected_fixture(*, paw=False, so=False, ql=False, nqf=0, gipaw=False,
                      semilocal=False, composite=1, angular=None,
                      core_index=1, orbital_index=1, empty_core=False,
                      null_augmentation=False):
    """Small, fully specified inputs for source branches absent in fixtures.

    These are parser test inputs, not physically usable pseudopotentials.
    Decimal literals and PAW products deliberately exercise binary64 parsing
    and the reader's actual arithmetic rather than precomputed dump answers.
    """
    ell = 1 if ql else 0
    attrs = {
        'generated': 'synthetic parser corpus', 'author': 'qe-rs', 'date': '2026',
        'comment': 'not a physical pseudopotential', 'element': 'He',
        'pseudo_type': 'SL' if semilocal else ('PAW' if paw else 'US'),
        'relativistic': 'full' if so else 'scalar', 'is_ultrasoft': 'F' if paw or semilocal else 'T',
        'is_paw': 'T' if paw else 'F', 'is_coulomb': 'F', 'has_so': 'T' if so else 'F',
        'has_wfc': 'T' if paw else 'F', 'has_gipaw': 'T' if gipaw else 'F',
        'paw_as_gipaw': 'F', 'core_correction': 'T', 'with_metagga_info': 'F',
        'functional': 'PBE', 'z_valence': '2.0', 'total_psenergy': '-1.25',
        'wfc_cutoff': '30', 'rho_cutoff': '120', 'l_max': str(ell),
        'l_max_rho': str(2 * ell), 'l_local': '-1', 'mesh_size': '4',
        'number_of_wfc': '1', 'number_of_proj': '1',
    }
    text = '<UPF version="2.0.1">\n<PP_HEADER ' + ' '.join(f'{key}="{value}"' for key, value in attrs.items()) + '/>\n'
    text += '<PP_MESH mesh="4" dx="0.125" xmin="-2" rmax="0.375" zmesh="2">\n'
    text += tag('PP_R', '0 0.125 0.25 0.375') + tag('PP_RAB', '4*0.125') + '</PP_MESH>\n'
    text += tag('PP_NLCC', '0.1 0.2 0.3 0.4') + tag('PP_LOCAL', '-4 -3 -2 -1')
    if semilocal:
        text += '<PP_SEMILOCAL>\n' + tag('PP_VNL.0', '1 2 3 4', 'l="0" j="1"') + '</PP_SEMILOCAL>\n'
    text += '<PP_NONLOCAL>\n' + tag('PP_BETA.1', '0.1 0.2 0.3 0.4', f'index="1" label="s" angular_momentum="{ell}" cutoff_radius_index="2" cutoff_radius="0.25" norm_conserving_radius="0.375"')
    text += tag('PP_DIJ', '1.5')
    if not semilocal:
        aug = f'q_with_l="{"T" if ql else "F"}" nqf="{nqf}" nqlc="0"'
        if paw:
            aug += f' shape="gaussian" cutoff_r="0.25" cutoff_r_index="2" augmentation_epsilon="{2 if null_augmentation else 0.0001}" l_max_aug="{2 * ell}"'
        text += '<PP_AUGMENTATION ' + aug + '>\n' + tag('PP_Q', '1')
        if paw:
            text += tag('PP_MULTIPOLES', ' '.join('1' for _ in range(2 * ell + 1)))
        if nqf > 0:
            text += tag('PP_QFCOEF', ' '.join('0.1' for _ in range(nqf * (2 * ell + 1))))
            text += tag('PP_RINNER', ' '.join('0.125' for _ in range(2 * ell + 1)))
        if not null_augmentation:
            if ql:
                for moment in range(0, 2 * ell + 1, 2):
                    text += tag(f'PP_QIJL.1.1.{moment}', '0.5 0.6 0.7 0.8', f'composite_index="{composite}" angular_momentum="{moment if angular is None else angular}"')
            else:
                text += tag('PP_QIJ.1.1', '0.5 0.6 0.7 0.8', f'composite_index="{composite}"')
        text += '</PP_AUGMENTATION>\n'
    text += '</PP_NONLOCAL>\n<PP_PSWFC>\n'
    text += tag('PP_CHI.1', '1 0.5 0.25 0', f'index="1" label="1s" l="{ell}" occupation="2" n="1" pseudo_energy="-0.5" cutoff_radius="0.25" ultrasoft_cutoff_radius="0.375"')
    text += '</PP_PSWFC>\n'
    if paw:
        text += '<PP_FULL_WFC>\n' + tag('PP_AEWFC.1', '0.1 0.2 0.3 0.4', 'index="1"')
        if so:
            text += tag('PP_AEWFC_REL.1', '0.05 0.1 0.15 0.2', 'index="1"')
        text += tag('PP_PSWFC.1', '0.2 0.3 0.4 0.5', 'index="1"') + '</PP_FULL_WFC>\n'
    text += tag('PP_RHOATOM', '0 1 2 3')
    if so:
        text += '<PP_SPIN_ORB>\n<PP_RELWFC.1 index="1" nn="1" jchi="0.5"/>\n'
        text += f'<PP_RELBETA.1 index="1" lll="{ell}" jjj="0.5"/>\n</PP_SPIN_ORB>\n'
    if paw:
        text += '<PP_PAW paw_data_format="2" core_energy="-1.25">\n' + tag('PP_OCCUPATIONS', '2')
        text += tag('PP_AE_NLCC', '0.2 0.3 0.4 0.5') + tag('PP_AE_VLOC', '-5 -4 -3 -2') + '</PP_PAW>\n'
    if gipaw:
        text += '<PP_GIPAW gipaw_data_format="2">\n'
        if empty_core:
            text += '<PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="0"/>\n'
        else:
            text += '<PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="1">\n'
            text += tag('PP_GIPAW_CORE_ORBITAL.1', '1 0.5 0.25 0.125', f'index="{core_index}" label="1s" n="1" l="0"')
            text += '</PP_GIPAW_CORE_ORBITALS>\n'
        text += '<PP_GIPAW_ORBITALS number_of_valence_orbitals="1">\n'
        text += f'<PP_GIPAW_ORBITAL.1 index="{orbital_index}" label="2s" l="0" cutoff_radius="0.25" ultrasoft_cutoff_radius="0.375">\n'
        text += tag('PP_GIPAW_WFS_AE', '0.1 0.2 0.3 0.4') + tag('PP_GIPAW_WFS_PS', '0.2 0.3 0.4 0.5')
        text += '</PP_GIPAW_ORBITAL.1>\n</PP_GIPAW_ORBITALS>\n<PP_GIPAW_VLOCAL>\n'
        text += tag('PP_GIPAW_VLOCAL_AE', '-5 -4 -3 -2') + tag('PP_GIPAW_VLOCAL_PS', '-4 -3 -2 -1')
        text += '</PP_GIPAW_VLOCAL>\n</PP_GIPAW>\n'
    return (text + '</UPF>\n').encode('ascii')


# The common dump serializes a real as a bare array word or a named scalar.
# Character values in the pinned types have different fixed widths.
REAL = re.compile(rb'((?:upf\.[a-z0-9_.]+ )?)([0-9A-Fa-f]{16})')
NAN = re.compile(rb'(?:upf\.[a-z0-9_.]+ )?NAN')


def compare_dump(expected, actual):
    left = expected.splitlines()
    right = left if expected is actual else actual.splitlines()
    counts = Counter()
    examples = []
    if len(left) != len(right):
        counts['line_count_mismatches'] += 1
        examples.append({'field': 'line_count', 'fortran': len(left), 'rust': len(right)})
    for index, (wanted, got) in enumerate(zip(left, right)):
        counts['lines'] += 1
        if b'SKIP' in wanted:
            counts['explicit_skip_lines'] += 1
        same = wanted == got
        if same and wanted.endswith(b'NAN') and NAN.fullmatch(wanted):
            counts['nan_values'] += 1
            counts['nan_classification_matches'] += 1
        w = REAL.fullmatch(wanted)
        g = w if same else REAL.fullmatch(got)
        if w and g and w[1] == g[1]:
            counts['real_values'] += 1
            first = int(w[2], 16)
            nan = is_nan_bits(first)
            if nan:
                counts['nan_values'] += 1
            second = first if same else int(g[2], 16)
            if first == second:
                counts['real_bit_matches'] += 1
                continue
            if nan and is_nan_bits(second):
                counts['nan_bit_differences'] += 1
                continue
        if same:
            counts['text_matches'] += 1
            continue
        counts['mismatched_lines'] += 1
        if len(examples) < 12:
            examples.append({'line': index, 'fortran': wanted.decode('ascii', errors='backslashreplace'), 'rust': got.decode('ascii', errors='backslashreplace')})
    counts['passed'] = not counts['mismatched_lines'] and not counts['line_count_mismatches']
    return {**counts, 'failure_examples': examples}


def split_output(output):
    before, marker, remaining = output.partition(b'@@UPF_DUMP_BEGIN\n')
    if not marker:
        return before, None
    data, ending, tail = remaining.partition(b'@@UPF_DUMP_END\n')
    if not ending or tail:
        raise RuntimeError('Malformed dump delimiters or trailing output')
    return before, data


def invoke(command, cwd, env):
    process = run(command, cwd, env=env, text=False, check=False)
    diagnostics, dump = split_output(process.stdout)
    return {'exit_code': process.returncode, 'diagnostics': diagnostics, 'dump': dump,
            'sha256': sha(process.stdout), 'prefix': process.stdout[:2000], 'stderr': process.stderr}


def compare_invocations(expected, actual, identical):
    entry = {'oracle_exit': expected['exit_code'], 'rust_exit': actual['exit_code'],
             'fortran_sha256': expected['sha256'], 'rust_sha256': actual['sha256']}
    left, right = expected['dump'], actual['dump']
    if left is None or right is None:
        entry.update(passed=False, failure='missing dump',
                     oracle_stderr=expected['stderr'].decode(errors='replace'),
                     rust_stdout=actual['prefix'].decode(errors='replace'))
        return entry
    # Reuse only identical dump counts. Keys reference already retained oracle
    # bytes. Process exits and diagnostics remain independent for every pair.
    if left == right:
        if left not in identical:
            identical[left] = compare_dump(left, left)
        entry.update(identical[left])
    else:
        entry.update(compare_dump(left, right))
    if expected['diagnostics'] != actual['diagnostics']:
        entry.update(passed=False, diagnostic_mismatch={
            'fortran': expected['diagnostics'].decode(errors='replace'),
            'rust': actual['diagnostics'].decode(errors='replace')})
    if expected['exit_code'] != 0 or actual['exit_code'] != 0:
        entry['passed'] = False
    return entry


def build_upf(compiler, work, files, env, options, executable, *, writer):
    """Share the unoptimized module objects between the reader and schema writer."""
    units, reader = files[:-1], files[-1]
    programs = [(reader, executable)]
    if options[0] == '-O0':
        run([compiler, *options, '-c', *units], cwd=work, env=env)
        units = [Path(name).stem + '.o' for name in units]
        programs.append(('writer_driver.f90', writer))
    for main_file, target in programs:
        harness.compile_program(compiler, work, [*units, main_file], env, options, target)


def main():
    parser = harness.comparison_parser(__doc__)
    parser.add_argument('--reader', choices=('new', 'v1', 'both'), default='new')
    args, source, compiler, env = harness.prepare(parser, serial=True, c_locale=True)
    report = {
        **harness.metadata(compiler, env, __file__, RUST_FILES, env_key="environment"),
        'schema_writer_driver_sha256': sha(WRITER_DRIVER.encode()),
        'platform': platform.platform(),
        'acceptance': 'Predeclared exact non-NaN real bits/NaN classification; exact status, text, shape, bounds and fixed characters. Original undefined data is never read by the oracle.',
        'nan_payload_policy': 'Shared dumps normalize NaN values to NAN. NaN sign and payload are not compared or counted as bit matches.',
        'limitations': ['Standalone serial parser validation, not readpp/DFT/MPI integration.', 'Shared dump uses explicit conservative source policies for undefined arrays; SKIP is not a comparison of their values.', 'Error-return scalars and array data are SKIP(error-output-policy), since original INTENT(OUT) values can become undefined.', 'Rust undefined masks and partial arrays are checked by unit/XML tests separately.', 'Schema inputs are generated with the unmodified original writer, not claimed to be tracked real-world input files.', 'V1 given v2 has an undefined original IERR; those combinations are deliberately excluded.', 'For missing-parent open failure, original xml_open_file CLOSE reads a NEWUNIT integer undefined after failed OPEN. Those runs remain in the strict report and are not converted to passes.'],
        'inputs': [], 'runs': [],
    }
    report['rust_sources'] = report.pop('rust_source_sha256')
    report['environment'].update({key: value for key, value in env.items() if key.startswith('GFORTRAN_')})
    readers = ('new', 'v1') if args.reader == 'both' else (args.reader,)
    with tempfile.TemporaryDirectory(prefix='qe-rs-upf-') as directory:
        temp = Path(directory)
        staged = harness.stage_sources(source, temp, SOURCE_FILES + INCLUDE_FILES, report)
        report['sources'] = {
            name: {'sha256': digest, 'bytes': (temp / Path(name).name).stat().st_size}
            for name, digest in report.pop('source_sha256').items()
        }
        for name in ('upf_dump.f90', 'upf_reader_driver.f90'):
            shutil.copyfile(repo / 'tools' / name, temp / name)
        (temp / 'writer_driver.f90').write_text(WRITER_DRIVER)
        modules = staged[:len(SOURCE_FILES)]
        writer = temp / 'schema-writer'
        compiled = harness.compile_oracles(
            compiler, temp, [*modules, 'upf_dump.f90', 'upf_reader_driver.f90'], env,
            ('-cpp', *harness.FORTRAN_FLAGS, '-fcheck=bounds'),
            build=partial(build_upf, writer=writer),
        )
        cases = []
        with harness.pinned_blobs(source) as read:
            for name, path, blob, features in FIXTURES:
                data = read(path, expected=blob)
                location = temp / name
                location.write_bytes(data)
                fixture = {'name': name, 'path': location, 'features': features, 'blob': blob, 'sha256': sha(data), 'legacy': features.startswith('v1')}
                if fixture['legacy']:
                    fixture['v1_reference_domain'] = 'undefined-runtime'
                    fixture['v1_undefined_reason'] = V1_REASON
                cases.append(fixture)
                if features.startswith('v2'):
                    generated = temp / ('schema-' + name)
                    run([writer, location, generated], cwd=temp, env=env)
                    cases.append({'name': 'schema-' + name, 'path': generated, 'features': features.replace('v2', 'schema'), 'generated_from_blob': blob, 'sha256': sha(generated.read_bytes()), 'legacy': False})
        synthetic = [
            ('synthetic-minimal.upf', small_fixture()),
            ('synthetic-coulomb.upf', small_fixture('is_coulomb="T"', local=False)),
            ('synthetic-metagga.upf', small_fixture('with_metagga_info="T"', tag('PP_TAUMOD', '1 2 3 4') + tag('PP_TAUATOM', '4 3 2 1'))),
            ('synthetic-missing-local.upf', small_fixture(local=False)),
            ('synthetic-unrecognized.upf', b'<unexpected>\n</unexpected>\n'),
            ('synthetic-us-polynomial.upf', projected_fixture(nqf=2)),
            ('synthetic-us-angular.upf', projected_fixture(ql=True)),
            ('synthetic-qij-index-error.upf', projected_fixture(composite=2)),
            ('synthetic-qijl-index-error.upf', projected_fixture(ql=True, composite=2)),
            ('synthetic-qijl-angular-error.upf', projected_fixture(ql=True, angular=1)),
            ('synthetic-paw-so.upf', projected_fixture(paw=True, so=True, ql=True)),
            ('synthetic-paw-null-qijl.upf', projected_fixture(paw=True, ql=True, null_augmentation=True)),
            ('synthetic-paw-null-qij.upf', projected_fixture(paw=True, null_augmentation=True)),
            ('synthetic-semilocal.upf', projected_fixture(semilocal=True)),
            ('synthetic-semilocal-so-error.upf', projected_fixture(semilocal=True, so=True)),
            ('synthetic-gipaw.upf', projected_fixture(gipaw=True)),
            ('synthetic-gipaw-empty-core.upf', projected_fixture(gipaw=True, empty_core=True)),
            ('synthetic-gipaw-core-index-error.upf', projected_fixture(gipaw=True, core_index=2)),
            ('synthetic-gipaw-orbital-index-error.upf', projected_fixture(gipaw=True, orbital_index=2)),
        ]
        # Both radius spellings and header/mesh reconciliation are independent
        # upstream paths, including the exact WRITE record on a disagreement.
        synthetic += [
            ('synthetic-explicit-rcutus.upf', projected_fixture().replace(b'norm_conserving_radius', b'ultrasoft_cutoff_radius')),
            ('synthetic-mesh-mismatch.upf', small_fixture().replace(b'mesh_size="4"', b'mesh_size="5"')),
            ('synthetic-semilocal-skip-local.upf', projected_fixture(semilocal=True).replace(b'l_local="-1"', b'l_local="0"')),
            ('synthetic-ieee.upf', small_fixture().replace(b'0.0 0.1 0.2 0.3', b'NaN +Infinity -Infinity -0.0').replace(b'-4.0 -3.0 -2.0 -1.0', b'1.7976931348623157D308 4.9406564584124654D-324 -2.2250738585072014D-308 -0D0')),
            ('synthetic-local-before-nlcc.upf', projected_fixture().replace(
                (tag('PP_NLCC', '0.1 0.2 0.3 0.4') + tag('PP_LOCAL', '-4 -3 -2 -1')).encode(),
                (tag('PP_LOCAL', '-4 -3 -2 -1') + tag('PP_NLCC', '0.1 0.2 0.3 0.4')).encode())),
            ('synthetic-relbeta-before-relwfc.upf', projected_fixture(so=True).replace(
                b'<PP_RELWFC.1 index="1" nn="1" jchi="0.5"/>\n<PP_RELBETA.1 index="1" lll="0" jjj="0.5"/>',
                b'<PP_RELBETA.1 index="1" lll="0" jjj="0.5"/>\n<PP_RELWFC.1 index="1" nn="1" jchi="0.5"/>')),
            ('synthetic-semilocal-missing-vnl.upf', projected_fixture(semilocal=True).replace(tag('PP_VNL.0', '1 2 3 4', 'l="0" j="1"').encode(), b'')),
            ('synthetic-spinorb-missing-relbeta.upf', projected_fixture(so=True).replace(b'<PP_RELBETA.1 index="1" lll="0" jjj="0.5"/>\n', b'')),
            ('synthetic-negative-projector-count.upf', small_fixture().replace(b'number_of_proj="0"', b'number_of_proj="-1"').replace(b'<PP_PSWFC>', b'<PP_NONLOCAL>\n<PP_DIJ>\n\n</PP_DIJ>\n</PP_NONLOCAL>\n<PP_PSWFC>')),
            ('synthetic-zero-mesh.upf', small_fixture().replace(b'mesh_size="4"', b'mesh_size="0"').replace(b'<PP_MESH mesh="4">', b'<PP_MESH mesh="0">')),
            ('synthetic-negative-mesh.upf', small_fixture().replace(b'mesh_size="4"', b'mesh_size="-1"').replace(b'<PP_MESH mesh="4">', b'<PP_MESH mesh="-1">')),
            ('synthetic-nonutf8-attribute-diagnostic.upf', small_fixture().replace(b'z_valence="2.0D0"', b'z_valence="bad\xff"')),
            ('synthetic-v2-ignored-indices.upf', re.sub(rb'(?<!_)index="1"', b'index="99"', projected_fixture(paw=True, so=True, ql=True))),
        ]
        schema_synthetic = {
            'synthetic-us-polynomial.upf', 'synthetic-us-angular.upf',
            'synthetic-paw-so.upf', 'synthetic-gipaw.upf',
            'synthetic-semilocal.upf',
        }
        for name, data in synthetic:
            location = temp / name; location.write_bytes(data)
            cases.append({'name': name, 'path': location, 'features': 'synthetic branch/error', 'sha256': sha(data), 'legacy': False})
            if name in schema_synthetic:
                generated = temp / ('schema-' + name)
                run([writer, location, generated], cwd=temp, env=env)
                schema_data = generated.read_bytes()
                cases.append({'name': 'schema-' + name, 'path': generated, 'features': 'schema synthetic branch', 'generated_from_sha256': sha(data), 'sha256': sha(schema_data), 'legacy': False})
                # Schema enforces indices ignored for historical v2 files.
                for tagname, category in ((b'pp_beta', 'beta'), (b'pp_chi', 'chi'),
                                          (b'pp_aewfc', 'aewfc'),
                                          (b'pp_aewfc_rel', 'aewfc-rel'),
                                          (b'pp_pswfc', 'full-pswfc')):
                    pattern = rb'(<'+tagname+rb'\s[^>]*?index\s*=\s*["\'])1(["\'])'
                    changed, count = re.subn(pattern, rb'\g<1>2\2', schema_data, count=1)
                    if not count:
                        continue
                    changed_name = 'schema-index-' + category + '-' + name
                    changed_location = temp / changed_name; changed_location.write_bytes(changed)
                    cases.append({'name': changed_name, 'path': changed_location, 'features': 'schema enforced index error', 'generated_from_sha256': sha(schema_data), 'sha256': sha(changed), 'legacy': False})
        cases.append({'name': 'missing-parent.upf', 'path': temp / 'absent-parent' / 'missing.upf', 'features': 'original open failure IERR81', 'sha256': None, 'legacy': False, 'reference_domain': 'undefined-runtime', 'undefined_reason': 'xml_open_file CLOSE reads IUN undefined by unsuccessful OPEN(NEWUNIT=IUN)'} )
        readonly = temp / 'synthetic-read-only.upf'
        readonly.write_bytes(small_fixture())
        readonly.chmod(0o444)
        cases.append({'name': readonly.name, 'path': readonly, 'features': 'existing file without write permission, GNU unspecified-ACTION fallback', 'sha256': sha(readonly.read_bytes()), 'legacy': False, 'file_mode': '0444'})
        report['inputs'] = [{key: value for key, value in case.items() if key != 'path'} for case in cases]
        report['corpus_sha256'] = sha(json.dumps(report['inputs'], sort_keys=True).encode())
        for reader in readers:
            identical = {}
            selected = [case for case in cases if reader == 'new' or case['legacy']]

            def evaluate(binary, cwd, *extra):
                return harness.map_cases(
                    lambda case: invoke([binary, case['path'], *extra], cwd, env), selected, env)

            # Finish a configuration before another one reopens the same files.
            oracles = {opt: evaluate(binary, temp, reader) for opt, (binary, _) in compiled.items()}
            for profile in args.profiles:
                name = harness.probe_name(__file__, legacy=reader == 'v1')
                binary = build_rust(repo, profile, name, env)
                observations = evaluate(binary, repo)
                for i, (case, actual) in enumerate(zip(selected, observations, strict=True)):
                    for optimization, (_, flags) in compiled.items():
                        expected = oracles[optimization][i]
                        reference_domain = case.get('v1_reference_domain' if reader == 'v1' else 'reference_domain', 'defined')
                        entry = {'reader': reader, 'case': case['name'], 'reference_domain': reference_domain,
                                 'rust_profile': profile, 'fortran_flags': flags}
                        entry.update(compare_invocations(expected, actual, identical))
                        report['runs'].append(entry)
    report['rust_sources_after'] = harness.source_hashes(RUST_FILES)
    report['source_snapshot_unchanged'] = report['rust_sources'] == report['rust_sources_after']
    report['passed'] = all(row['passed'] for row in report['runs']) and report['source_snapshot_unchanged']
    report['summary'] = {
        'inputs': len(report['inputs']), 'independent_process_comparisons': len(report['runs']),
        'passed_comparisons': sum(row['passed'] for row in report['runs']),
        'failed_comparisons': sum(not row['passed'] for row in report['runs']),
        **{key: sum(row.get(key, 0) for row in report['runs']) for key in (
            'lines', 'real_values', 'real_bit_matches', 'nan_values',
            'nan_bit_differences', 'nan_classification_matches', 'text_matches', 'explicit_skip_lines')},
        'by_reader_and_reference_domain': [
            {'reader': reader, 'reference_domain': domain,
             'comparisons': sum(row['reader'] == reader and row['reference_domain'] == domain for row in report['runs']),
             'passed_comparisons': sum(row['reader'] == reader and row['reference_domain'] == domain and row['passed'] for row in report['runs']),
             'failed_comparisons': sum(row['reader'] == reader and row['reference_domain'] == domain and not row['passed'] for row in report['runs'])}
            for reader in readers for domain in ('defined', 'undefined-runtime')
        ],
    }
    return harness.write_report(args.report, report)


if __name__ == "__main__":
    harness.cli(main, "UPF")
