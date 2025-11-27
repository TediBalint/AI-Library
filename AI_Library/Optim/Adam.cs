using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim
{
	public class Adam : Optimizer
	{
		private double b1;
		private double b2;
		private double eps;
		private double b1_t;
		private double b2_t;
		private double weight_decay;

		private List<double> m_params;
		private List<double> v_params;
		public Adam(List<Value> _parameters, double _lr = 0.001, double _b1 = 0.9, double _b2 = 0.999, double _eps = 1e-4, double _weight_decay = 0.01,
			GradClipping gradClipping = GradClipping.None, double grad_limit = 1.0)
		: base(_parameters, _lr, Regularization.None, gradClipping, grad_limit)
		{
			weight_decay = _weight_decay;
			b1 = _b1;
			b1_t = 1.0;
			b2 = _b2;
			b2_t = 1.0;
			eps = _eps;

			m_params = Enumerable.Repeat(0.0, parameters.Count).ToList();
			v_params = Enumerable.Repeat(0.0, parameters.Count).ToList();
		}

		public override void step()
		{
			base.step();
			b1_t *= b1;
			b2_t *= b2;
			for (int i = 0; i < parameters.Count; i++)
			{
				Value param = parameters[i];
				m_params[i] = b1 * m_params[i] + (1 - b1) * param.grad;
				v_params[i] = b2 * v_params[i] + (1 - b2) * param.grad * param.grad;
				double m_t = m_params[i] / (1 - b1_t);
				double v_t = Math.Sqrt(v_params[i] / (1 - b2_t));
				param.data -= m_t * lr / (v_t + eps);
				param.data = param.data * (1 - lr * weight_decay);
			}

		}


	}
}
