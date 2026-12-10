# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '.github/workflows/scripts/install_hpn_sdk.sh'
APT_HELPER = SCRIPT.with_name('configure_worker_apt.sh')
URL = ('https://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/2.1.3/'
       'hpnsdk2.1.3-ubuntu2404-202611121836-x86_64.bin')
MIRRORS = ('mirrors.tuna.tsinghua.edu.cn', 'mirrors.ustc.edu.cn', 'mirrors.aliyun.com')


def mock_path(bin_directory):
    inherited = os.environ.get('PATH')
    return os.pathsep.join((str(bin_directory), inherited)) if inherited else str(bin_directory)


class HpnSdkInstallTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.calls = self.root / 'calls'
        self.wget = self.root / 'wget-log'
        self.install = self.root / 'install-log'
        (self.bin / 'wget').write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$*" > "$WGET_LOG"\n'
            'while (( $# )); do if [[ $1 == -O ]]; then output=$2; break; fi; shift; done\n'
            'if [[ ${EMPTY_DOWNLOAD:-0} == 0 ]]; then printf "installer\\n" > "$output"; else : > "$output"; fi\n'
            'exit "${WGET_RC:-0}"\n')
        (self.bin / 'bash').write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$*" > "$INSTALL_LOG"\n'
            'exit "${INSTALL_RC:-0}"\n')
        for path in self.bin.iterdir():
            path.chmod(0o755)

    def tearDown(self):
        self.temporary.cleanup()

    def run_install(self, url, extra_environment=None):
        environment = dict(os.environ, PATH=mock_path(self.bin),
                           HPN_SDK_URL=url, WGET_LOG=str(self.wget), INSTALL_LOG=str(self.install))
        environment.update(extra_environment or {})
        return subprocess.run(['/bin/bash', str(SCRIPT)], env=environment,
                              capture_output=True, text=True)

    def test_empty_url_preserves_image_builtin_sdk(self):
        result = self.run_install('')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('image-builtin', result.stdout)
        self.assertFalse(self.wget.exists())
        self.assertFalse(self.install.exists())

    def test_explicit_url_downloads_and_installs_once(self):
        result = self.run_install(URL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(URL, result.stdout)
        self.assertIn(URL, self.wget.read_text())
        self.assertIn('--tries=3', self.wget.read_text())
        self.assertIn('--max-redirect=0', self.wget.read_text())
        self.assertIn('--quiet', self.wget.read_text())
        self.assertIn('--install --force', self.install.read_text())
        self.assertEqual(self.wget.read_text().count(URL), 1)
        self.assertEqual(self.install.read_text().count('--install --force'), 1)

    def test_untrusted_or_non_https_urls_fail_before_download(self):
        for url in ('http://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/sdk.bin',
                    'https://example.invalid/hpn-sdk/sdk.bin',
                    'https://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/sdk.txt'):
            with self.subTest(url=url):
                result = self.run_install(url)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('HPN_SDK_URL', result.stderr)
        self.assertFalse(self.wget.exists())
        self.assertFalse(self.install.exists())

    def test_install_failure_does_not_fallback_to_image(self):
        result = self.run_install(URL, {'INSTALL_RC': '9'})
        self.assertEqual(result.returncode, 9)
        self.assertNotIn('image-builtin', result.stdout)

    def test_download_failure_does_not_run_installer_or_fallback(self):
        result = self.run_install(URL, {'WGET_RC': '7'})
        self.assertEqual(result.returncode, 7)
        self.assertNotIn('image-builtin', result.stdout)
        self.assertFalse(self.install.exists())

    def test_empty_download_does_not_run_installer(self):
        result = self.run_install(URL, {'EMPTY_DOWNLOAD': '1'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('installer is empty', result.stderr)
        self.assertFalse(self.install.exists())

    def test_query_parameters_and_fragments_are_rejected_without_logging_them(self):
        for suffix in ('?Signature=secret-value&Expires=123', '?', '#fragment', '#', '?cache=1', '\n'):
            with self.subTest(suffix=suffix):
                result = self.run_install(URL + suffix)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('HPN_SDK_URL', result.stderr)
                self.assertNotIn('secret-value', result.stdout + result.stderr)
                self.assertFalse(self.wget.exists())
                self.assertFalse(self.install.exists())



class WorkerAptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.log = self.root / 'calls'
        self.apt_dir = self.root / 'etc' / 'apt'
        self.settings = self.apt_dir / 'apt.conf.d' / '99zz-pccl-ci-mirror'
        self.settings.parent.mkdir(parents=True)
        self.sources = self.apt_dir / 'pccl-ci-sources.list'
        self.legacy = self.apt_dir / 'sources.list'
        self.legacy.write_text('original legacy source\n')
        self.deb822 = self.apt_dir / 'sources.list.d' / 'ubuntu.sources'
        self.deb822.parent.mkdir()
        self.deb822.write_text('original deb822 source\n')
        self.environment = dict(os.environ, PATH=mock_path(self.bin),
                                TEST_APT_LOG=str(self.log), TEST_SETTINGS=str(self.settings))
        mock = self.bin / 'apt-get'
        mock.write_text(
            '#!/bin/bash\n'
            'set -eu\n'
            '[[ ! -e $TEST_SETTINGS && " $* " == *" update "* ]] || exit 2\n'
            'printf "%s\\n" "$*" >> "$TEST_APT_LOG"\n'
            'for arg in "$@"; do\n'
            '  if [[ $arg == Dir::Etc::sourcelist=* ]]; then\n'
            '    source_file=${arg#*=}\n'
            '    head -1 "$source_file" >> "$TEST_APT_LOG"\n'
            '    grep -qF "https://$SUCCESS_MIRROR/ubuntu/" "$source_file" && exit 0\n'
            '  fi\n'
            'done\n'
            'exit 100\n')
        mock.chmod(0o755)
        timeout = self.bin / 'timeout'
        timeout.write_text('#!/bin/bash\n[[ "$1 $2 $3" == "-k 10s 180s" ]] || exit 2\nshift 3\nexec "$@"\n')
        timeout.chmod(0o755)

    def configure(self, success='', codename='noble'):
        return subprocess.run(['/bin/bash', '-c', 'source "$1"; configure_worker_apt "$2" "$3"',
                               'worker-apt-test', str(APT_HELPER), codename, str(self.apt_dir)],
                              env=dict(self.environment, SUCCESS_MIRROR=success),
                              capture_output=True, text=True)

    def assert_mirror_order(self, expected):
        calls = self.log.read_text().splitlines()
        self.assertEqual(len(calls), 2 * len(expected))
        for args, source, mirror in zip(calls[::2], calls[1::2], expected):
            self.assertIn('Dir::Etc::sourceparts=-', args)
            self.assertIn('APT::Update::Error-Mode=any', args)
            self.assertIn('APT::Get::List-Cleanup=false', args)
            self.assertIn(f'https://{mirror}/ubuntu/', source)

    def assert_original_sources_unchanged(self):
        self.assertEqual(self.legacy.read_text(), 'original legacy source\n')
        self.assertEqual(self.deb822.read_text(), 'original deb822 source\n')

    def test_uses_first_successful_mirror_for_system_apt(self):
        selected = MIRRORS[0]
        result = self.configure(success=selected)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'Selected Ubuntu mirror for this worker: {selected}', result.stderr)
        self.assert_mirror_order(MIRRORS[:1])
        config = self.settings.read_text()
        self.assertIn(f'Dir::Etc::sourcelist "{self.sources}";', config)
        self.assertIn('Dir::Etc::sourceparts "-";', config)
        self.assertIn('APT::Update::Error-Mode "any";', config)
        self.assertIn('Acquire::Retries "2";', config)
        sources = self.sources.read_text()
        self.assertEqual(sources.count(f'https://{selected}/ubuntu/'), 4)
        for pocket in ('noble', 'noble-updates', 'noble-backports', 'noble-security'):
            self.assertIn(f' {pocket} main restricted universe multiverse\n', sources)
        self.assertIn('signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg', sources)
        self.assert_original_sources_unchanged()

    def test_can_select_ustc_after_tsinghua_fails(self):
        result = self.configure(success=MIRRORS[1])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_mirror_order(MIRRORS[:2])
        self.assertIn(f'https://{MIRRORS[1]}/ubuntu/', self.sources.read_text())
        self.assertTrue(self.settings.is_file())

    def test_can_select_aliyun_only_after_both_preferred_mirrors_fail(self):
        result = self.configure(success=MIRRORS[2])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_mirror_order(MIRRORS)
        self.assertIn(f'https://{MIRRORS[2]}/ubuntu/', self.sources.read_text())

    def test_all_mirrors_failed_no_default_fallback(self):
        result = self.configure()
        self.assertEqual(result.returncode, 100)
        self.assertIn('All configured Ubuntu mirrors failed', result.stderr)
        self.assert_mirror_order(MIRRORS)
        self.assertFalse(self.settings.exists())
        self.assertFalse(self.sources.exists())
        self.assert_original_sources_unchanged()

    def test_invalid_codename_stops_before_probing(self):
        result = self.configure(codename='noble\ninvalid')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.settings.exists())


if __name__ == '__main__':
    unittest.main()
