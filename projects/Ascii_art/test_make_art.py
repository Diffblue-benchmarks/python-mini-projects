#!/usr/bin/env python3

import pytest
import numpy as np
import cv2
import sys
import os
from io import StringIO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_art import img_to_ascii, print_out_ascii, symbols_list, threshold_list


class TestImgToAscii:
    def test_basic_image_conversion(self):
        image = np.zeros((400, 200), dtype=np.uint8)
        image[:200, :100] = 50
        image[:200, 100:] = 150
        image[200:, :100] = 100
        image[200:, 100:] = 200
        result = img_to_ascii(image)
        assert result is not None
        assert isinstance(result, np.ndarray)

    def test_uniform_black_image(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        result = img_to_ascii(image)
        assert result is not None
        unique_values = np.unique(result)
        assert len(unique_values) == 1
        assert unique_values[0] == 0

    def test_uniform_white_image(self):
        image = np.full((100, 100), 255, dtype=np.uint8)
        result = img_to_ascii(image)
        assert result is not None
        unique_values = np.unique(result)
        assert len(unique_values) == 1
        assert unique_values[0] == len(threshold_list) - 1

    def test_output_shape_is_smaller(self):
        image = np.zeros((400, 400), dtype=np.uint8)
        result = img_to_ascii(image)
        assert result.shape[0] < image.shape[0]
        assert result.shape[1] < image.shape[1]

    def test_threshold_values_applied_correctly(self):
        image = np.array([
            [0, 25, 49],
            [50, 75, 99],
            [100, 125, 149],
            [150, 175, 199],
            [200, 225, 255]
        ], dtype=np.uint8)
        image_large = cv2.resize(image, (200, 400))
        result = img_to_ascii(image_large)
        assert result is not None
        assert np.max(result) <= len(threshold_list) - 1
        assert np.min(result) >= 0

    def test_grayscale_gradient(self):
        gradient = np.linspace(0, 255, 1000).reshape(100, 10).astype(np.uint8)
        gradient_large = cv2.resize(gradient, (200, 400))
        result = img_to_ascii(gradient_large)
        assert result is not None
        unique_values = np.unique(result)
        assert len(unique_values) > 1


class TestPrintOutAscii:
    def test_print_single_row(self, capsys):
        array = np.array([[0, 1, 2, 3, 4, 5]])
        print_out_ascii(array)
        captured = capsys.readouterr()
        expected_symbols = [symbols_list[i % len(symbols_list)] for i in range(6)]
        assert captured.out.strip() == "".join(expected_symbols)

    def test_print_multiple_rows(self, capsys):
        array = np.array([[0, 1], [2, 3]])
        print_out_ascii(array)
        captured = capsys.readouterr()
        lines = captured.out.strip().split('\n')
        assert len(lines) == 2
        assert lines[0] == symbols_list[0] + symbols_list[1]
        assert lines[1] == symbols_list[2] + symbols_list[3]

    def test_print_empty_array(self, capsys):
        array = np.array([]).reshape(0, 0)
        print_out_ascii(array)
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_symbol_wrapping(self, capsys):
        array = np.array([[6, 7, 8]])
        print_out_ascii(array)
        captured = capsys.readouterr()
        expected = symbols_list[0] + symbols_list[1] + symbols_list[2]
        assert captured.out.strip() == expected

    def test_all_symbols_used(self, capsys):
        array = np.array([[i for i in range(len(symbols_list))]])
        print_out_ascii(array)
        captured = capsys.readouterr()
        assert captured.out.strip() == "".join(symbols_list)


class TestIntegration:
    def test_full_pipeline_with_sample_image(self):
        sample_image_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            "sample_image.png"
        )
        if os.path.exists(sample_image_path):
            image = cv2.imread(sample_image_path, 0)
            assert image is not None
            result = img_to_ascii(image)
            assert result is not None
            assert result.shape[0] > 0
            assert result.shape[1] > 0

    def test_full_pipeline_with_synthetic_image(self, capsys):
        image = np.random.randint(0, 256, (400, 400), dtype=np.uint8)
        ascii_art = img_to_ascii(image)
        print_out_ascii(ascii_art)
        captured = capsys.readouterr()
        assert len(captured.out) > 0
        lines = captured.out.strip().split('\n')
        assert len(lines) == ascii_art.shape[0]
        for line in lines:
            assert all(c in symbols_list for c in line)


class TestConstants:
    def test_symbols_list_not_empty(self):
        assert len(symbols_list) > 0

    def test_threshold_list_not_empty(self):
        assert len(threshold_list) > 0

    def test_threshold_list_is_sorted(self):
        assert threshold_list == sorted(threshold_list)

    def test_threshold_list_starts_at_zero(self):
        assert threshold_list[0] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
