"""Verify the reviewed submission and create its source-only upload archive."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'my_submission'
RECORD = ROOT / 'validation/local-linux.json'
RUNTIME = (
    'solution.py', 'backbone.py', 'gdn_cuda_kernels.cu',
    'gdn_prefill_triton.py', 'gdn_int8.py',
)
FILES = tuple(sorted(RUNTIME + (
    'requirements.txt', 'README.md', 'final_presentation.pptx',
    'docs/backbone.pdf', 'docs/conv1d_decode.pdf', 'docs/conv1d_prefill.pdf',
    'docs/gated_rmsnorm.pdf', 'docs/gdn_decode.pdf', 'docs/gdn_prefill.pdf',
)))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_source():
    record = json.loads(RECORD.read_text(encoding='utf-8'))
    expected = record['submission_files']
    if set(expected) != set(FILES):
        raise ValueError('Validation record must describe exactly the 14 submission files')
    data = {}
    for name in FILES:
        path = SOURCE / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or unsupported submission file: ' + name)
        content = path.read_bytes()
        if sha256(content) != expected[name]['sha256'] or len(content) != expected[name]['bytes']:
            raise ValueError('File differs from the reviewed submission: ' + name)
        if name.endswith('.py'):
            compile(content, name, 'exec')
        if name.endswith('.pdf') and not content.startswith(b'%PDF-'):
            raise ValueError('Invalid PDF header: ' + name)
        data[name] = content
    for name in RUNTIME:
        if sha256(data[name]) != record['runtime_source']['files_sha256'][name]:
            raise ValueError('Runtime differs from the successful Linux candidate: ' + name)
    with zipfile.ZipFile(SOURCE / 'final_presentation.pptx') as deck:
        slides = [name for name in deck.namelist()
                  if name.startswith('ppt/slides/slide')
                  and name.endswith('.xml') and '/' not in name[len('ppt/slides/'):]]
        if deck.testzip() is not None or len(slides) != 9:
            raise ValueError('Presentation must contain nine intact slides')
        for name in deck.namelist():
            if name.endswith('.rels'):
                if any(item.get('TargetMode') == 'External' for item in ET.fromstring(deck.read(name))):
                    raise ValueError('Presentation contains an external relationship')
    return data


def build_archive(data, output):
    output = output.resolve()
    if output.suffix.lower() != '.zip':
        raise ValueError('Output path must end in .zip')
    if output.is_relative_to(SOURCE) or output.is_relative_to(ROOT / 'validation'):
        raise ValueError('Write generated archives outside source and validation directories')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='submission-', dir=output.parent) as tmp:
        archive = Path(tmp) / output.name
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
            for name, content in data.items():
                # Fixed metadata makes repeated builds deterministic in one Python/zlib environment.
                item = zipfile.ZipInfo('my_submission/' + name, date_time=(1980, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                item.compress_type = zipfile.ZIP_DEFLATED
                zipped.writestr(item, content, compresslevel=9)
        with zipfile.ZipFile(archive) as zipped:
            if zipped.testzip() is not None:
                raise ValueError('Generated ZIP failed its CRC check')
            if zipped.namelist() != ['my_submission/' + name for name in FILES]:
                raise ValueError('Generated ZIP contains unexpected files')
            for name, content in data.items():
                if zipped.read('my_submission/' + name) != content:
                    raise ValueError('Generated ZIP member mismatch: ' + name)
        checksum = sha256(archive.read_bytes())
        archive.replace(output)
    sidecar = output.with_suffix('.sha256')
    sidecar.write_text(checksum + '  ' + output.name + '\n', encoding='ascii')
    print('Archive: ' + str(output))
    print('SHA-256: ' + checksum)
    print('Checksum: ' + str(sidecar))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify reviewed files without building an archive')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/submission_ready.zip', help='output ZIP path')
    args = parser.parse_args()
    try:
        data = verify_source()
        print('Verified 14 reviewed submission files and all five Linux-validated runtime hashes.')
        if not args.check:
            build_archive(data, args.output)
    except (OSError, ValueError, KeyError, SyntaxError, zipfile.BadZipFile, ET.ParseError) as error:
        parser.exit(1, 'Error: ' + str(error) + '\n')


if __name__ == '__main__':
    main()
