function valid = nmss(bboxes, confidences)
% NMSS Non-Maximum Suppression. Removes overlapping detections.
%   valid = nmss(bboxes, confidences) returns logical mask of surviving detections.

IOU_THRESHOLD = 0.3;

[~, sort_idx] = sort(confidences, 'descend');
bboxes = bboxes(sort_idx, :);
n = size(bboxes, 1);
is_valid = true(1, n);

for i = 1:n
    if ~is_valid(i), continue; end
    for j = (i+1):n
        if is_valid(j) && compute_iou(bboxes(i,:), bboxes(j,:)) > IOU_THRESHOLD
            is_valid(j) = false;
        end
    end
end

% Restore original ordering
rev_idx(sort_idx) = 1:n;
valid = is_valid(rev_idx);
end

function iou = compute_iou(bb1, bb2)
% COMPUTE_IOU Intersection over Union between two bounding boxes.
    xi1 = max(bb1(1), bb2(1));
    yi1 = max(bb1(2), bb2(2));
    xi2 = min(bb1(3), bb2(3));
    yi2 = min(bb1(4), bb2(4));
    iw = xi2 - xi1 + 1;
    ih = yi2 - yi1 + 1;
    if iw > 0 && ih > 0
        intersection = iw * ih;
        area1 = (bb1(3) - bb1(1) + 1) * (bb1(4) - bb1(2) + 1);
        area2 = (bb2(3) - bb2(1) + 1) * (bb2(4) - bb2(2) + 1);
        iou = intersection / (area1 + area2 - intersection);
    else
        iou = 0;
    end
end
