function cascade_classifier = training_cascade_classifier(pos_list, neg_list, blocks, ...
    F_target, f_max, d_min)
% TRAINING_CASCADE_CLASSIFIER Train AdaBoost cascade classifier.
%   F_target: target overall false positive rate
%   f_max: max false positive rate per level
%   d_min: min detection rate per level

cascade_classifier = {};
F_i = 1;
level = 0;

while F_i > F_target
    level = level + 1;
    fprintf('Level %d:\n', level);
    f_i = 1;

    % AdaBoost initialization
    npos = size(pos_list, 1);
    nneg = size(neg_list, 1);
    nall = npos + nneg;
    sample_weights = [ones(npos, 1) / (2*npos); ones(nneg, 1) / (2*nneg)];

    strong_classifier = [];
    alpha_list = [];
    strong_confidence = zeros(nall, 1);
    img_list = [pos_list; neg_list];
    y = [ones(npos, 1); zeros(nneg, 1)];

    while f_i > f_max
        sample_weights = sample_weights / sum(sample_weights);

        % Sample random blocks and find best weak classifier
        sampled_blocks = datasample(blocks, 250, 1, 'Replace', false);
        best_error = inf;
        best_classifier = [];
        best_predicted = [];

        for j = 1:250
            bbox = sampled_blocks(j, :);
            cellsize = [(bbox(4)-bbox(2)+1)/2, (bbox(3)-bbox(1)+1)/2];

            % Extract block patches
            patch_list = cell(nall, 1);
            for ni = 1:nall
                patch_list{ni} = img_list{ni}(bbox(2):bbox(4), bbox(1):bbox(3));
            end

            X = getHOGs(patch_list, cellsize, [2 2]);
            svm_model = fitcsvm(X, y);
            cur_conf = X * svm_model.Beta + svm_model.Bias;

            % Search for optimal weak threshold
            errors = zeros(npos, 1);
            for t = 1:npos
                predicted = (cur_conf >= cur_conf(t));
                errors(t) = sum(sample_weights .* abs(predicted - y));
            end
            [err, idx] = min(errors);
            weak_th = cur_conf(idx);

            if err < best_error
                best_error = err;
                best_classifier = [bbox'; svm_model.Beta; svm_model.Bias; weak_th];
                best_predicted = (cur_conf >= weak_th);
            end
        end

        % Update AdaBoost weights
        beta_t = best_error / (1 - best_error);
        misclassified = abs(best_predicted - y);
        sample_weights = sample_weights .* (beta_t .^ (1 - misclassified));
        alpha_t = log(1 / beta_t);

        strong_confidence = strong_confidence + alpha_t * best_predicted;

        % Determine threshold to maintain minimum detection rate
        min_detect_pos = round(d_min * npos);
        sorted_pos_conf = maxk(strong_confidence(1:npos), min_detect_pos);
        threshold = sorted_pos_conf(end);

        strong_predicted = (strong_confidence >= threshold);
        f_i = sum(strong_predicted(npos+1:end)) / nneg;

        strong_classifier = [strong_classifier, best_classifier];
        alpha_list = [alpha_list, alpha_t];
        fprintf('  f_i -> %f\n', f_i);
    end

    d_i = sum(strong_predicted(1:npos)) / npos;
    F_i = F_i * f_i;
    fprintf('  F_i -> %f\n', F_i);

    cascade_classifier{level} = struct( ...
        'strong_cf', strong_classifier, ...
        'alpha', alpha_list, ...
        'strong_Th', threshold);

    % Re-mine hard negatives for next level
    if F_i > F_target
        neg_list = getimglist_for_train('INRIAPerson/Train/neg/', 128, 64, 0);
        [neg_list, ~, ~] = detect_cascade_samples(neg_list, [], cascade_classifier);
    end
end
end
