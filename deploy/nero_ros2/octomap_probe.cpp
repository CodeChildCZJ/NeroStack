// Copyright 2026 The RPent Authors. Licensed under the Apache License, Version 2.0.
// Acceptance-test helper: query the standard OctoMap library, not a custom decoder.
#include <octomap/OcTree.h>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  octomap::OcTree tree(std::stod(argv[2]));
  if (std::string(argv[1]) == "binary") tree.readBinaryData(std::cin);
  else tree.readData(std::cin);
  if (!std::cin) return 3;
  const auto* node = tree.search(std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]));
  std::cout << (node ? (tree.isNodeOccupied(node) ? 1 : 0) : -1) << '\n';
}
