function [test_bboxes, test_confidences, test_image_ids] = detect_cascade( ...
    cascade_classifier, test_dir, stride, window_size, n_scale, reduce_ratio)
% DETECT_CASCADE Run sliding window detection with cascade classifier.

test_bboxes = [];
test_confidences = [];
test_image_ids = cell(0, 1);

testfiles = dir(test_dir);
testfiles = testfiles(3:end);
n = size(testfiles, 1);

for i = 1:n
    if rem(i, 20) == 0
        fprintf('Processing %d/%d\n', i, n);
    end
    test_img = rgb2gray(imread(fullfile(test_dir, testfiles(i).name)));
    [samples, bboxes] = get_sliding_window_samples(test_img, stride, ...
        window_size, n_scale, reduce_ratio, 3);
    [~, bboxes, confidences] = detect_cascade_samples(samples, bboxes, cascade_classifier);

    if ~isempty(confidences)
        is_max = nmss(bboxes, confidences);
        cur_bboxes = bboxes(is_max, :);
        cur_confs = confidences(is_max);
        n_det = size(cur_bboxes, 1);

        test_bboxes = [test_bboxes; cur_bboxes];
        test_confidences = [test_confidences; cur_confs];
        test_image_ids = [test_image_ids; repmat({testfiles(i).name}, n_det, 1)];
    end
end
end
