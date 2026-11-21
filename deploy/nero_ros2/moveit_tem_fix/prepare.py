# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Backport MoveIt PR #3828 cleanup ordering onto exactly the 2.5.10 source."""

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "820de5b9721f8d82deae1a8fcac910ea09862a8a71ca5d56a8904939f5f0c490"
UPSTREAM_PR = "https://github.com/moveit/moveit2/pull/3828"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("MoveIt 2.5.10 source hash mismatch")
    before = """  private_executor_->cancel();
  if (private_executor_thread_.joinable())
    private_executor_thread_.join();
  private_executor_.reset();
"""
    after = """  if (private_executor_)
    private_executor_->cancel();
  if (private_executor_thread_.joinable())
    private_executor_thread_.join();
  // Backport of upstream PR #3828: keep the plugin loaded until its node is gone.
  callback_handler_.reset();
  if (private_executor_ && controller_mgr_node_)
    private_executor_->remove_node(controller_mgr_node_);
  private_executor_.reset();
  controller_manager_.reset();
  controller_mgr_node_.reset();
"""
    text = source.decode("utf-8")
    if text.count(before) != 1:
        raise ValueError("Expected exactly one original TEM destructor")
    patched = text.replace(before, after).encode("utf-8")
    args.output.write_bytes(patched)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "upstream_pr": UPSTREAM_PR,
                "source_sha256": SOURCE_SHA256,
                "patched_sha256": hashlib.sha256(patched).hexdigest(),
                "moveit_version": "2.5.10",
                "upstream_release_contains_fix": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
