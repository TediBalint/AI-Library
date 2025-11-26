using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim
{
	public class SGD : Optimizer
	{
		private double lambda;
		public SGD(List<Value> _parameters, double _lr=0.001, Regularization _regularization = Regularization.None, double _lambda = 0.0001,
			GradClipping gradClipping = GradClipping.None, double grad_limit = 0.1	
		) 
		: base(_parameters, _lr, _regularization, gradClipping, grad_limit)
		{
			lambda = _lambda;
		}
		public override void step()
		{
			base.step();
			if(regularization == Regularization.None)  foreach (Value param in parameters) param.data -= param.grad * lr;
			else if(regularization == Regularization.L1)
			{
				double l1 = L1Norm;
				foreach (Value param in parameters) param.data -= (param.grad + lambda * l1) * lr;
			}
			else
			{
				double l2 = L2Norm;
				foreach (Value param in parameters) param.data -= (param.grad + lambda * l2) * lr;
			}
		}
		
	}
}
