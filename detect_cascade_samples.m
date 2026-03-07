function [samples, bboxes, confidences] = detect_cascade_samples(samples, bboxes, cascade_classifier)
% DETECT_CASCADE_SAMPLES Filter samples through multi-level cascade classifier.

if ~exist('bboxes', 'var'), bboxes = 0; end
num_levels = size(cascade_classifier, 1);
num_samples = size(samples, 1);

for level = 1:num_levels
    strong_cf = cascade_classifier{level}.strong_cf;
    block_bboxes = strong_cf(1:4, :);
    w_list = strong_cf(5:40, :);
    b_list = strong_cf(41, :);
    weak_thresholds = strong_cf(42, :);
    alpha = cascade_classifier{level}.alpha;
    threshold = cascade_classifier{level}.strong_Th;

    num_weak = size(w_list, 2);
    confidences = 0;

    for j = 1:num_weak
        w = w_list(:, j);
        b = b_list(:, j);
        bbox = block_bboxes(:, j);
        cellsize = [(bbox(4)-bbox(2)+1)/2, (bbox(3)-bbox(1)+1)/2];

        % Extract sub-patches for this weak classifier
        cut_samples = cell(num_samples, 1);
        for ns = 1:num_samples
            cut_samples{ns} = samples{ns}(bbox(2):bbox(4), bbox(1):bbox(3));
        end

        X = getHOGs(cut_samples, cellsize, [2 2]);
        weak_conf = X * w + b;
        weak_pred = (weak_conf >= weak_thresholds(j));
        confidences = confidences + weak_pred * alpha(j);
    end

    % Keep only samples passing this level
    passed = (confidences >= threshold);
    samples = samples(passed);
    bboxes = bboxes(passed, :);
    confidences = confidences(passed);
    num_samples = size(samples, 1);
end
end
