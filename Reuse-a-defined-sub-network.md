    @staticmethod
    def classifier(x, scope='class', reuse=None):
        with tf.variable_scope(scope, reuse=reuse):
            w_dt_0 = weight_variable([dense_output, cl_n_first])
            b_dt_0 = bias_variable([cl_n_first])
            dt_h_fc0 = tf.nn.relu(tf.matmul(x, w_dt_0) + b_dt_0)

            w_dt_1 = weight_variable([cl_n_first, cl_n_second])
            b_dt_1 = bias_variable([cl_n_second])
            dt_h_fc1 = tf.nn.relu(tf.matmul(dt_h_fc0, w_dt_1) + b_dt_1)

            w_dt_2 = weight_variable([cl_n_second, 2])
            b_dt_2 = bias_variable([2])
            lo_gits_cl = tf.matmul(dt_h_fc1, w_dt_2) + b_dt_2

        return lo_gits_cl