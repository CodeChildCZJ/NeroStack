// Copyright 2026 The RPent Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <memory>
#include <image_proc/rectify.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>

int main(int argc, char ** argv)
{
  // Reuse the official node; avoid dlclose while OpenCV workers still run.
  cv::setNumThreads(0);
  rclcpp::init(argc, argv);
  {
    auto node = std::make_shared<image_proc::RectifyNode>(rclcpp::NodeOptions());
    rclcpp::spin(node);
  }
  rclcpp::shutdown();
  return 0;
}
