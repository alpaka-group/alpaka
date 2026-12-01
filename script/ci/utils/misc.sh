#!/usr/bin/env bash

#
# Copyright 2026 Simeon Ehrig
# SPDX-License-Identifier: MPL-2.0
#

: "${APCI_ALPAKA_ROOT?'APCI_ALPAKA_ROOT is not defined. Root directory of the alpaka project'}"

# shellcheck source=script/ci/utils/color_echo.sh
source "${APCI_ALPAKA_ROOT}/script/ci/utils/color_echo.sh"

# display bash stack trace
trace() {
    echo "TRACE: "
    for ((i = ${#FUNCNAME[@]} - 1; i; i--)); do
        printf '%*s%s() %s:%s\n' "$((${#FUNCNAME[@]} - "$i"))" '' \
            "${FUNCNAME[i]}" "${BASH_SOURCE[i]}" "${BASH_LINENO[i - 1]}"
    done
}

exit_error() {
    error_msg "$1"
    trace

    if [[ $# -lt 2 ]]; then
        exit 1
    else
        exit "$2"
    fi
}

# Parse compiler version string with the shape of compiler_name@compiler_version and
# store result in variables compiler_name and compiler_version.
#
# Example:
#
# parse_compiler_version gcc@15
# echo $compiler_name # output: gcc
# echo $compiler_version # output: 15
parse_compiler_version() {
    if ! echo "$1" | grep -q '@'; then
        exit_error "parse_compiler_version(): No @ in variable string '${1}'"
    fi

    IFS='@' read -r compiler_name compiler_version <<<"$1"

    export compiler_name
    export compiler_version
}

# parse a string containing a version number to a format, which can be compare in a if statement
#
# e.g.  if [ "$(version "${APCI_ROCM}")" -ge "$(version "6.0.0")" ]; then
#
# allowed version numbers:
# - major: 7
# - major.minor: 7.1
# - major-minor.patch: 7.1.2
# - major-minor.patch.subpatch: 7.1.2.8
function version { echo "$@" | awk -F. '{ printf("%d%03d%03d%03d\n", $1,$2,$3,$4); }'; }

# If an error occurs (command does not return 0), try running the command again.
# Usage: retry_cmd command arg1 arg2 ...
#
# Configure variables
# - RETRY_CMD_MAX: number of retires (default 10)
# - RETRY_CMD_WAIT: wait N seconds between two tries (default 1)
# - RETRY_CONTINUE: If RETRY_CONTINUE=ON is set, the CI will continue instead stopping via
#       exit_error().
retry_cmd() {
    if [[ $# -lt 1 ]]; then
        exit_error "retry_cmd requires at least one argument."
    fi

    echo_green "$*"
    (
        set +euo pipefail
        local max_tries="${RETRY_CMD_MAX:-10}"

        # time in seconds
        local wait_time="${RETRY_CMD_WAIT:-1}"

        for ((i = 0; i < max_tries; ++i)); do
            "$@"
            result="$?"

            if [[ "$result" -eq 0 ]]; then
                return 0
            fi

            script_warn "Attempt #${i} to run '$*' failed"
            sleep "$wait_time"
        done
        if [[ -z ${RETRY_CONTINUE+x} ]] || [[ "${RETRY_CONTINUE}" != "ON" ]]; then
            exit_error "run '$*' failed" "$result"
        else
            return "$result"
        fi
    )
}

# display command and execute it
echo_run() {
    echo_green "$*"
    "$@"
}

# Run a command suppress the output if the error code is 0.
# If the error code is non 0, display output and run exit_error.
quiet_run() {
    if [[ $# -lt 1 ]]; then
        exit_error "quiet_run requires at least one argument."
    fi

    echo_green "$*"

    local set_options=$-
    exit_no_non_zero=$(
        echo "${set_options}" | grep -q -v 'e'
        echo "$?"
    )

    local log_file
    log_file=$(mktemp)

    # disable temporary exit on non zero, that log can be displayed
    if [[ ${exit_no_non_zero} -eq 1 ]]; then
        set +e
    fi

    "$@" >"${log_file}" 2>&1
    local exit_code=$?

    if [[ ${exit_no_non_zero} -eq 1 ]]; then
        set -e
    fi

    if [[ "${exit_code}" != 0 ]]; then
        cat "${log_file}"
    fi

    rm "${log_file}"

    if [[ ${exit_code} -ne 0 ]]; then
        exit_error "failed cmd: " "$@"
    fi
}

# does an 'apt update' only if no 'apt update' was done before
# ATTENTION: If you add a new ppa no 'apt update' is performed. Instead call directly
# `DEBIAN_FRONTEND=noninteractive apt update`.
lazy_apt_update() {
    if [[ -n ${TMPDIR+x} ]]; then
        local laze_update_file="${TMPDIR}/lazy_apt_update"
    elif [[ -n ${TMP+x} ]]; then
        local laze_update_file="${TMP}/lazy_apt_update"
    else
        local laze_update_file=/tmp/lazy_apt_update
    fi

    if [[ ! -f "${laze_update_file}" ]]; then
        retry_cmd sudo DEBIAN_FRONTEND=noninteractive apt update
        touch "${laze_update_file}"
    fi
}

# Check if the apt packages are already installed.
# If not, perform `lazy_apt_update` and `apt install`.
#
# Note: If all apt packages are already pre installed,
# no error-prone `apt update` and `apt install` is executed.
#
# ATTENTION: If you add a new ppa call use
# `DEBIAN_FRONTEND=noninteractive apt update` and
# `DEBIAN_FRONTEND=noninteractive apt install` directly.
lazy_apt_install() {
    local installed_apt_packages
    # a typical output line of apt list --installed is:
    # readline-common/noble,now 8.2-4build1 all [installed,automatic]
    # grep: checks for the installed word after the first `/`
    # cut: takes everything before the first `/`
    mapfile -t installed_apt_packages < <(apt list --installed 2>/dev/null |
        grep -E '^[^/]*/.*installed' |
        cut -d '/' -f 1)

    local missing_packages=()

    #local search_package
    for search_package in "$@"; do
        local package_is_installed=no
        #local installed_package
        for installed_package in "${installed_apt_packages[@]}"; do
            if [[ "${installed_package}" == "${search_package}" ]]; then
                package_is_installed=yes
                break
            fi
        done
        if [[ "${package_is_installed}" == no ]]; then
            # deleting elements from an array is pretty complicated
            # therefore do the opposite and add it
            missing_packages+=("${search_package}")
        fi
    done

    if ((${#missing_packages[@]} != 0)); then
        script_warn "following packages are missing: ${missing_packages[*]}"
        lazy_apt_update
        quiet_run sudo DEBIAN_FRONTEND=noninteractive \
            apt install \
            --no-install-recommends -y \
            "${missing_packages[@]}"
    else
        echo_green "Skip installing apt packages: $*"
    fi
}

# Print a string to install a specific version of an apt package.
#
# Args:
#   1. Name of the package
#   2. Version searching for
#
# If you want to install a specific version an apt package you have to
# set the exact version which can contain a patch level, distribution
# depending patch level and more. The function is searching for a
# apt version, which matches best the given version string.
#
# The printed value can be directly used in a `apt install` command.
apt_package_version() {
    if [[ $# -lt 1 ]]; then
        exit_error "apt_package_version(): no package name set."
    fi

    if [[ $# -lt 2 ]]; then
        exit_error "apt_package_version(): no package version set."
    fi

    local apt_ver
    # search for a specific version
    # if more than one apt version matches the given version, take the latest version
    apt_ver=$(apt list --all-versions "$1" |
        cut -d " " -f 2 |
        grep "$2" |
        sort -V | tail -n 1)

    if [[ "${apt_ver}" == "" ]]; then
        exit_error "apt_package_version(): Didn't find any apt version for package $1 with version $2 ."
    fi

    echo "$1=$apt_ver"
}

# Run wget with different output options, depending if it is executed locally or in the CI.
#
# Args:
#  - 1. Source URL
#  - 2. Target file location
ci_wget() {
    if [[ $# -lt 1 ]]; then
        exit_error "ci_wget(): 1. Argument is missing: No source is defined."
    fi

    if [[ $# -lt 2 ]]; then
        exit_error "ci_wget(): 2. Argument is missing: No target is defined."
    fi

    if [[ -n ${CI+x} ]]; then
        # be quite in the CI
        retry_cmd wget --quiet "$1" -O "$2"
    else
        retry_cmd wget "$1" -O "$2"
    fi
}

# print a variable in the format `name=value`, if the value is not empty
# usage: echo_if_not_empty <variable_name>
echo_if_not_empty() {
    if [[ $# -lt 1 ]]; then
        exit_error "echo_if_not_empty(): no variable name set."
    fi

    local var_name="$1"
    if [[ "${!var_name}" != "" ]]; then
        echo -n "${var_name}=${!var_name}"
    fi
}

# print a variable in the format `name=value`, if the value is not empty
# ignores unbound variables
# usage: echo_if_not_empty_and_set <variable_name>
echo_if_not_empty_and_set() {
    if [[ $# -lt 1 ]]; then
        exit_error "echo_if_not_empty_and_set(): no variable name set."
    fi

    local var_name="$1"
    if [[ -n "${!var_name+x}" && "${!var_name}" != "" ]]; then
        echo -n "${var_name}=${!var_name}"
    fi
}
